import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

def geocode_with_openstreetmap(location_name: str) -> dict:
    """Uses OpenStreetMap's Nominatim API to convert a landmark name 
    into latitude and longitude coordinates. No API key needed.
    """
    # CRITICAL: OSM requires a unique, descriptive User-Agent header. 
    # Do NOT leave this as generic stock headers, or they will block your IP.
    headers = {
        "User-Agent": "UniqueStudentTravelPlannerAgent_v1_kommu/1.0 (contact: kommu.shanmukh@gmail.com)"
    }
    
    encoded_query = requests.utils.quote(location_name)
    url = f"https://nominatim.openstreetmap.org/search?q={encoded_query}&format=json&limit=1"
    
    try:
        response = requests.get(url, headers=headers)
        
        # Guard rail for rate limiting/server errors
        if response.status_code != 200:
            return {"error": f"OSM Server returned status code {response.status_code}"}
            
        data = response.json()
        if data:
            return {
                "location": location_name,
                "latitude": float(data[0]["lat"]),
                "longitude": float(data[0]["lon"])
            }
        return {"error": f"No coordinates found for '{location_name}'."}
        
    except Exception as e:
        return {"error": f"Geocoding connection failed: {str(e)}"}


def calculate_matrix_time(origin_lat, origin_lon, dest_lat, dest_lon) -> dict:
    """Uses DistanceMatrix.ai to calculate accurate driving data 
    between two specific coordinate coordinates. Requires free API key.
    """
    api_key = os.getenv("DISTANCE_MATRIX_API_KEY")
    if not api_key:
        return {"error": "Missing DISTANCE_MATRIX_API_KEY in environment variables."}
        
    # Format coordinates as "lat,lng" string arrays
    origins = f"{origin_lat},{origin_lon}"
    destinations = f"{dest_lat},{dest_lon}"
    
    url = f"https://api.distancematrix.ai/maps/api/distancematrix/json?origins={origins}&destinations={destinations}&key={api_key}"
    
    try:
        response = requests.get(url).json()
        
        # Check if the global structure returned OK
        if "rows" in response and response["rows"]:
            element = response["rows"][0]["elements"][0]
            
            if element["status"] == "OK":
                return {
                    "distance_text": element["distance"]["text"],
                    "duration_seconds": element["duration"]["value"],
                    "duration_minutes": round(element["duration"]["value"] / 60, 2)
                }
            return {"error": f"Element routing status error: {element['status']}"}
        return {"error": "Unexpected JSON response structure from DistanceMatrix.ai"}
        
    except Exception as e:
        return {"error": f"Distance Matrix call failed: {str(e)}"}


# ==========================================
# EXECUTION PIPELINE TEST
# ==========================================
if __name__ == "__main__":
    print("🔄 Step 1: Geocoding 'Charminar, Hyderabad' via OpenStreetMap...")
    start_point = geocode_with_openstreetmap("Charminar, Hyderabad")
    print("📍 Result:", start_point)
    
    # Enforce OpenStreetMap's 1-request-per-second requirement policy
    print("\n⏳ Pausing for 1.5 seconds to comply with OpenStreetMap fair-use policy...")
    time.sleep(1.5)
    
    print("\n🔄 Step 2: Geocoding 'Golconda Fort, Hyderabad' via OpenStreetMap...")
    end_point = geocode_with_openstreetmap("Golconda Fort, Hyderabad")
    print("📍 Result:", end_point)
    
    # Handoff step to DistanceMatrix.ai if both locations resolved cleanly
    if "error" not in start_point and "error" not in end_point:
        print("\n🚗 Step 3: Routing coordinates through DistanceMatrix.ai...")
        
        route_results = calculate_matrix_time(
            origin_lat=start_point["latitude"],
            origin_lon=start_point["longitude"],
            dest_lat=end_point["latitude"],
            dest_lon=end_point["longitude"]
        )
        
        print("\n🏁 Final Verified Matrix Data:")
        print(f"• Route: {start_point['location']} ➔ {end_point['location']}")
        if "error" not in route_results:
            print(f"• Total Distance: {route_results['distance_text']}")
            print(f"• Est. Drive Time: {route_results['duration_minutes']} Minutes")
        else:
            print("❌ Matrix Error:", route_results["error"])
    else:
        print("\n❌ Execution halted due to geocoding errors.")


        