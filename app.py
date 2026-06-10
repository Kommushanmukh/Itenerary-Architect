import os
import json
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

# Import the state type and nodes we built
from agent_pipeline import PlanState, planner_node, geographer_node

load_dotenv()

# ==========================================
# 1. THE ROUTING LOGIC (INSPECTOR EDGE)
# ==========================================
def routing_logic(state: PlanState) -> str:
    """Decision engine analyzing state and determining next step."""
    print("\n🔍 [Edge: Inspector] Evaluating itinerary quality...")
    
    current_iteration = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)
    validation_errors = state.get("validation_errors", [])
    validation_warnings = state.get(
    "validation_warnings",
    []
)
    has_unfixable_error = state.get(
        "has_unfixable_error",
        False
)
    
    # Check if we've hit the iteration limit
    if current_iteration >= max_iterations:
        print(f"⚠️ Max refinement iterations ({max_iterations}) reached.")
        if validation_errors:
            print(f"📋 Returning itinerary with {len(validation_errors)} known constraint(s).")
            print("💡 Tip: Some geographic constraints may be impossible to fix by reordering.")
        else:
            print("✅ Itinerary is valid!")
        return "finish"
    
    # Check validation errors
    # Check for impossible constraints first
    if has_unfixable_error:
        print("⛔ Unfixable itinerary constraint detected.")
        print("🛑 Skipping replanning because the issue cannot be solved by route refinement.")
        return "finish"

    # Normal validation errors
    if validation_errors:
        print(f"❌ Found {len(validation_errors)} logistical issue(s).")
        print("🔄 Attempting intelligent refinement (Planner will adjust routes)...")
        return "re_plan"
    if validation_warnings:
        print(f"⚠️ Found {len(validation_warnings)} warning(s).")
        print("📌 Returning itinerary with advisory notes.")
        return "finish"
    print("✅ All constraints satisfied!")
    return "finish"

# ==========================================
# 2. BUILDING THE AGENTIC WORKFLOW GRAPH
# ==========================================

workflow = StateGraph(PlanState)

# Add nodes
workflow.add_node("planner_agent", planner_node)
workflow.add_node("geographer_agent", geographer_node)

# Set entry point
workflow.set_entry_point("planner_agent")

# Direct edges
workflow.add_edge("planner_agent", "geographer_agent")

# Conditional routing
workflow.add_conditional_edges(
    "geographer_agent",
    routing_logic,
    {
        "re_plan": "planner_agent",
        "finish": END
    }
)

# Compile the graph
app = workflow.compile()

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("🚀 Initializing Autonomous Itinerary Architect...")
    print("=" * 60)
    
    user_query = input("\n📍 Enter your travel request:\n> ").strip()
    
    if not user_query:
        print("❌ Travel request cannot be empty. Using default example...")
        user_query = (
            "Give me a compact 1-day itinerary in Hyderabad with exactly two stops. "
            "First, take me to Charminar at 09:00 AM. Immediately after, I want to drive "
            "across town to Ramoji Film City. Keep things efficient."
        )
    
    initial_state: PlanState = {
        "user_prompt": user_query,
        "raw_itinerary": None,
        "validation_errors": [],
        "validation_warnings": [],
        "has_unfixable_error": False,
        "iteration_count": 0,
        "max_iterations": 3,
        "last_llm_used": "gemini"
    }
    
    # Run the graph with safety limit
    config = {"recursion_limit": 10}
    
    print(f"📍 User Request:\n{user_query}\n")
    
    try:
        final_state = app.invoke(initial_state, config=config)
        
        print("\n" + "=" * 60)
        print("🏆 FINAL ITINERARY RESULT")
        print("=" * 60)
        
        if final_state.get("raw_itinerary"):
            print(json.dumps(final_state["raw_itinerary"], indent=2))
        else:
            print("❌ No itinerary was generated.")
        
        print("\n" + "=" * 60)
        print(f"📊 Execution Summary:")
        print(f"   Iterations: {final_state.get('iteration_count', 0)}/{final_state.get('max_iterations', 3)}")
        print(f"   Last LLM: {final_state.get('last_llm_used', 'unknown')}")
        
        if final_state.get("validation_errors"):
            print(f"   ⚠️ Remaining Issues:")
            for error in final_state["validation_errors"]:
                print(f"      - {error}")
        else:
            print(f"   ✅ No validation errors")

        if final_state.get("validation_warnings"):
            print("   ⚠️ Warnings:")
            for warning in final_state["validation_warnings"]:
                print(f"      - {warning}")
                
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()