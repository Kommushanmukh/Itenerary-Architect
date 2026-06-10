import os
import time
import requests
import hashlib
from dotenv import load_dotenv
from typing import TypedDict, List, Optional, Annotated, Dict
import operator
from pydantic import BaseModel, Field
from datetime import datetime, timedelta
def parse_time(time_str: str) -> datetime:
    """Convert HH:MM string into datetime object."""
    return datetime.strptime(time_str, "%H:%M")


def calculate_expected_arrival(
    arrival_time: str,
    duration_hours: float,
    travel_minutes: float
) -> datetime:
    """
    Calculates when the next stop should realistically begin.
    """
    start_time = parse_time(arrival_time)

    return (
        start_time
        + timedelta(hours=duration_hours)
        + timedelta(minutes=travel_minutes)
    )

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

# ==========================================
# RATE LIMITING & CACHING UTILITIES
# ==========================================
class CachedGeocode:
    """Simple in-memory cache for geocoding and distance matrix results."""
    def __init__(self, ttl_seconds=3600):
        self.geocode_cache: Dict[str, dict] = {}
        self.distance_cache: Dict[str, dict] = {}
        self.ttl = ttl_seconds
        self.timestamps = {}

    def get_geocode(self, location: str) -> Optional[dict]:
        key = hashlib.md5(location.lower().encode()).hexdigest()
        if key in self.geocode_cache:
            if datetime.now() - self.timestamps.get(key, datetime.now()) < timedelta(seconds=self.ttl):
                return self.geocode_cache[key]
        return None

    def set_geocode(self, location: str, result: dict):
        key = hashlib.md5(location.lower().encode()).hexdigest()
        self.geocode_cache[key] = result
        self.timestamps[key] = datetime.now()

    def get_distance(self, origin_lat, origin_lon, dest_lat, dest_lon) -> Optional[dict]:
        key = f"{origin_lat}|{origin_lon}|{dest_lat}|{dest_lon}"
        if key in self.distance_cache:
            if datetime.now() - self.timestamps.get(key, datetime.now()) < timedelta(seconds=self.ttl):
                return self.distance_cache[key]
        return None

    def set_distance(self, origin_lat, origin_lon, dest_lat, dest_lon, result: dict):
        key = f"{origin_lat}|{origin_lon}|{dest_lat}|{dest_lon}"
        self.distance_cache[key] = result
        self.timestamps[key] = datetime.now()

# Global cache instance
geo_cache = CachedGeocode(ttl_seconds=3600)

# Rate limiting tracker
class RateLimiter:
    def __init__(self, min_interval_seconds: float):
        self.min_interval = min_interval_seconds
        self.last_call_time = 0

    def wait_if_needed(self):
        elapsed = time.time() - self.last_call_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_call_time = time.time()

osm_limiter = RateLimiter(1.2)  # 1.2s between OSM calls
distance_limiter = RateLimiter(0.5)  # 0.5s between DistanceMatrix calls

# ==========================================
# 1. PYDANTIC SCHEMA DEFINITIONS
# ==========================================
class ItineraryStop(BaseModel):
    location_name: str = Field(description="The specific clean text name of the landmark (e.g., 'Charminar').")
    arrival_time: str = Field(description="Estimated arrival time in 24-hour HH:MM format (e.g., '09:30').")
    duration_hours: float = Field(description="How long the visitor spends at this location.")
    activity: str = Field(description="Brief description of what the user will do there.")

class DayPlan(BaseModel):
    day_number: int = Field(description="Sequential day index, starting at 1.")
    stops: List[ItineraryStop] = Field(description="Chronologically ordered list of destinations.")

class CompleteItinerary(BaseModel):
    trip_name: str = Field(description="A catchy title for this custom itinerary.")
    itinerary_days: List[DayPlan] = Field(description="The collection of days making up the total trip.")
    special_notes: str = Field(default="", description="Any special constraints or notes about the itinerary.")

# ==========================================
# 2. LANGGRAPH STATE DEFINITION
# ==========================================
class PlanState(TypedDict):
    user_prompt: str                # Initial user request
    raw_itinerary: Optional[dict]   # The current structured itinerary draft
    validation_errors: List[str]    # Operational errors caught by the Geographer
    validation_warnings: List[str]  # Operational warnings caught by the Geographer
    has_unfixable_error: bool
    iteration_count: int            # Track refinement attempts to prevent infinite loops
    max_iterations: int             # Hard cap on iterations
    last_llm_used: str              # Track which LLM was used (gemini or groq)

# ==========================================
# 3. CORE GEOGRAPHIC UTILITIES (TOOLS) WITH CACHING & RATE LIMITING
# ==========================================
def geocode_with_openstreetmap(location_name: str) -> dict:
    """Converts a landmark name into latitude/longitude with caching and rate limiting."""
    
    # Check cache first
    cached = geo_cache.get_geocode(location_name)
    if cached:
        print(f"  📍 [CACHED] {location_name}")
        return cached
    
    # Respect rate limits
    osm_limiter.wait_if_needed()
    
    headers = {
        "User-Agent": "ItineraryArchitect_v2_kommu/1.0 (contact: kommu.dev.testing@gmail.com)"
    }
    encoded_query = requests.utils.quote(location_name)
    url = f"https://nominatim.openstreetmap.org/search?q={encoded_query}&format=json&limit=1"
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200 and response.json():
            data = response.json()
            result = {"latitude": float(data[0]["lat"]), "longitude": float(data[0]["lon"])}
            geo_cache.set_geocode(location_name, result)  # Cache the result
            return result
        return {"error": f"Could not find coordinates for '{location_name}'."}
    except Exception as e:
        return {"error": f"Geocoding error for '{location_name}': {str(e)}"}

def calculate_matrix_time(origin_lat, origin_lon, dest_lat, dest_lon) -> dict:
    """Calculates driving details between coordinates with caching and rate limiting."""
    
    # Check cache first
    cached = geo_cache.get_distance(origin_lat, origin_lon, dest_lat, dest_lon)
    if cached:
        print(f"  📊 [CACHED] Distance matrix")
        return cached
    
    # Respect rate limits
    distance_limiter.wait_if_needed()
    
    api_key = os.getenv("DISTANCE_MATRIX_API_KEY")
    if not api_key:
        return {"error": "DISTANCE_MATRIX_API_KEY not set"}
    
    origins = f"{origin_lat},{origin_lon}"
    destinations = f"{dest_lat},{dest_lon}"
    url = f"https://api.distancematrix.ai/maps/api/distancematrix/json?origins={origins}&destinations={destinations}&key={api_key}"
    
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if "rows" in data and data["rows"]:
                element = data["rows"][0]["elements"][0]
                if element["status"] == "OK":
                    result = {
                        "distance_text": element["distance"]["text"],
                        "duration_minutes": round(element["duration"]["value"] / 60, 2)
                    }
                    geo_cache.set_distance(origin_lat, origin_lon, dest_lat, dest_lon, result)
                    return result
        return {"error": "Failed to route spatial matrix data"}
    except Exception as e:
        return {"error": f"Distance matrix error: {str(e)}"}

# ==========================================
# 4. LLM INITIALIZATION WITH FALLBACK
# ==========================================
def get_structured_llm(use_groq: bool = False):
    """Initialize LLM with automatic fallback from Gemini to Groq."""
    try:
        if use_groq:
            print("🟢 Using Groq LLM (fallback mode)")
            llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)
        else:
            print("🔵 Using Gemini LLM (primary mode)")
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
        
        return llm.with_structured_output(CompleteItinerary)
    except Exception as e:
        print(f"⚠️ LLM initialization error: {e}")
        # Try fallback
        if not use_groq:
            print("🔄 Switching to Groq fallback...")
            return get_structured_llm(use_groq=True)
        raise

def planner_node(state: PlanState) -> dict:
    print("\n🤖 [Node: Planner] Generating/Refining Travel Schedule...")
    
    system_instruction = "You are an expert travel architect. Output data matching the schema. Keep routes compact."
    
    current_iteration = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)
    
    if current_iteration >= max_iterations:
        print(f"⚠️ Max iterations ({max_iterations}) reached. Stopping refinement.")
        return {
            "raw_itinerary": state.get("raw_itinerary"),
            "validation_errors": [],
            "validation_warnings": [],
            "has_unfixable_error": False,
            "iteration_count": current_iteration,
            "last_llm_used": state.get("last_llm_used", "gemini")
        }
    
    # Decide which LLM to use
    use_groq = state.get("last_llm_used") == "groq" or (current_iteration > 1)
    
    try:
        structured_planner = get_structured_llm(use_groq=use_groq)
    except Exception as e:
        print(f"❌ LLM initialization failed: {e}")
        return {
            "raw_itinerary": state.get("raw_itinerary"),
            "validation_errors": [f"LLM error: {str(e)}"],
            "has_unfixable_error": False,
            "validation_warnings": [],
            "iteration_count": current_iteration,
            "last_llm_used": state.get("last_llm_used", "gemini")
        }
    
    if state.get("validation_errors"):
        print("⚠️ Addressing validation errors flagged by Geographer...")
        refinement_prompt = (
            f"Your previous itinerary draft had logistical errors:\n"
            f"{chr(10).join(['- ' + err for err in state['validation_errors']])}\n\n"
            f"Please regenerate the structured itinerary, adjusting the sequence or timing to fix these errors. "
            f"Original request: {state['user_prompt']}"
        )
        messages = [
            SystemMessage(content=system_instruction),
            HumanMessage(content=state["user_prompt"]),
            AIMessage(content=f"Previous Draft: {str(state['raw_itinerary'])}"),
            HumanMessage(content=refinement_prompt)
        ]
    else:
        messages = [
            SystemMessage(content=system_instruction),
            HumanMessage(content=state["user_prompt"])
        ]

    try:
        response = structured_planner.invoke(messages)
        return {
            "raw_itinerary": response.model_dump(),
            "validation_errors": [],
            "has_unfixable_error": False,
            "validation_warnings": [],
            "iteration_count": current_iteration + 1,
            "last_llm_used": "groq" if use_groq else "gemini"
        }
    except Exception as e:
        print(f"❌ Planner execution error: {e}")
        # Try fallback to Groq if Gemini failed
        if not use_groq:
            print("🔄 Retrying with Groq...")
            return planner_node({
                **state,
                "last_llm_used": "groq",
                "iteration_count": current_iteration
            })
        return {
            "raw_itinerary": state.get("raw_itinerary"),
            "validation_errors": [f"Planner error: {str(e)}"],
            "validation_warnings": [],
            "iteration_count": current_iteration + 1,
            "last_llm_used": "groq",
            "has_unfixable_error": False
        }

# ==========================================
# 5. NODE 2: THE GEOGRAPHER NODE (VALIDATOR)
# ==========================================
def geographer_node(state: PlanState) -> dict:
    print("\n🌍 [Node: Geographer] Validating distances and travel constraints...")
    
    # If no itinerary exists, skip validation
    if not state.get("raw_itinerary"):
        print("⚠️ No itinerary to validate. Skipping geographer check.")
        return {"validation_errors": [],
                 "has_unfixable_error": False,
                 "validation_warnings": []}
    
    itinerary = state["raw_itinerary"]
    errors = []
    warnings = []
    has_unfixable_error = False
    
    # Smart constraint: adjust based on iteration count (be more lenient on retries)
    current_iteration = state.get("iteration_count", 1)
    base_max_drive = 45.0
    MAX_ALLOWED_DRIVE_MINUTES = base_max_drive + (current_iteration * 5)  # More lenient with retries
    
    for day in itinerary.get("itinerary_days", []):
        stops = day.get("stops", [])
        if len(stops) < 2:
            continue
        
        print(f"🔍 Checking Day {day['day_number']}...")
        
        for i in range(len(stops) - 1):
            stop_a = stops[i]
            stop_b = stops[i + 1]
            
            print(f" ➔ {stop_a['location_name']} → {stop_b['location_name']}")
            
            # Geocode both locations (cached)
            geo_a = geocode_with_openstreetmap(stop_a["location_name"])
            geo_b = geocode_with_openstreetmap(stop_b["location_name"])
            
            if "error" in geo_a or "error" in geo_b:
                errors.append(f"Day {day['day_number']}: Could not map '{stop_a['location_name']}' or '{stop_b['location_name']}'")
                continue
            
            # Calculate driving time (cached)
            matrix = calculate_matrix_time(
                geo_a["latitude"], geo_a["longitude"],
                geo_b["latitude"], geo_b["longitude"]
            )
            
            if "error" in matrix:
                errors.append(f"Day {day['day_number']}: Routing failed between '{stop_a['location_name']}' and '{stop_b['location_name']}'")
                continue
            
            drive_time = matrix["duration_minutes"]
            distance = matrix["distance_text"]
            print(f"    ✓ {drive_time} mins ({distance})")
            
                        # --------------------------------------------------
            # TIMELINE VALIDATION
            # --------------------------------------------------
            try:
                expected_arrival = calculate_expected_arrival(
                    arrival_time=stop_a["arrival_time"],
                    duration_hours=stop_a["duration_hours"],
                    travel_minutes=drive_time
                )

                actual_arrival = parse_time(stop_b["arrival_time"])

                tolerance_minutes = 15

                earliest_allowed = expected_arrival - timedelta(
                    minutes=tolerance_minutes
                )

                if actual_arrival < earliest_allowed:
                    errors.append(
                        f"Day {day['day_number']}: "
                        f"Impossible schedule between "
                        f"'{stop_a['location_name']}' and "
                        f"'{stop_b['location_name']}'. "
                        f"Earliest reasonable arrival is "
                        f"{earliest_allowed.strftime('%H:%M')}" 
                        f"but itinerary specifies "
                        f"{stop_b['arrival_time']}."
                    )

            except Exception as e:
                errors.append(
                    f"Day {day['day_number']}: "
                    f"Time validation failed for "
                    f"'{stop_a['location_name']}' → "
                    f"'{stop_b['location_name']}'. "
                    f"Reason: {str(e)}"
                )
            
            # Constraint check
            if drive_time > MAX_ALLOWED_DRIVE_MINUTES:

                warning_msg = (
                    f"Day {day['day_number']}: "
                    f"'{stop_a['location_name']}' to "
                    f"'{stop_b['location_name']}' "
                    f"takes {drive_time}min "
                    f"(limit: {MAX_ALLOWED_DRIVE_MINUTES}min). "
                    f"Try reordering stops or choosing closer alternatives."
                )

                warnings.append(warning_msg)
    return {
    "validation_errors": errors,
    "validation_warnings": warnings,
    "has_unfixable_error": has_unfixable_error
}


# ==========================================
# 6. PIPELINE RUNNER SIMULATION
# ==========================================
if __name__ == "__main__":
    initial_state: PlanState = {
        "user_prompt": (
            "Give me a 1-day itinerary in Hyderabad.Exactly two stops.First Charminar.Then Ramoji Film City."
        ),
        "raw_itinerary": None,
        "validation_errors": [],
        "validation_warnings": [],
        "has_unfixable_error": False,
        "iteration_count": 0,
        "max_iterations": 3,
        "last_llm_used": "gemini"
    }
    
    # ─── STEP 1: RUN THE PLANNER ───
    planner_output = planner_node(initial_state)
    initial_state.update(planner_output)
    
    # ─── STEP 2: RUN THE GEOGRAPHER ───
    geographer_output = geographer_node(initial_state)
    initial_state.update(geographer_output)
    
    # Print the evaluation outcome
    print("\n🏁 --- PIPELINE EVALUATION COMPLETE ---")
    if geographer_output["validation_errors"]:
        print("⚠️ Logistical Constraints Found:")
        for error in geographer_output["validation_errors"]:
            print(f" - {error}")
    else:
        print("✅ Success! The itinerary is geographically valid.")