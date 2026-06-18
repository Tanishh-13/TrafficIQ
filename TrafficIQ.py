from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Dict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
import json
import requests
from datetime import datetime

def parse_llm_json(response):

    return json.loads(
        response.content
        .replace("```json", "")
        .replace("```", "")
        .strip()
    )

load_dotenv()

model1 = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

#define state 

class TrafficState(TypedDict):
    
    query: str

    planner_output: Dict

    traffic_data: dict
    weather_data: dict
    event_data: dict

    answer: str

#function to read prompts from the txt files within prompts folder
def load_prompt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

#node1 for human to llm planning and further communication to 3 parallel agents

def planner_node(state: TrafficState):

    planner_prompt = (
    load_prompt("prompts/planner_prompt.txt")
    .replace("{query}", state["query"])
)
    
    response = model1.invoke(planner_prompt)

    planner_data = parse_llm_json(response)

    return {"planner_output": planner_data}

#router layer to smartly call only the api's which are required

def router(state:TrafficState):

    return state["planner_output"]["required_sources"]

#node2 for weather agent

def weather_node(state:TrafficState):

    prompt = (
    load_prompt("prompts/weather_prompt.txt")
    .replace("{query}", state["query"])
    .replace("{planner_output}", str(state["planner_output"]))
)

    response = model1.invoke(prompt)

    weather_info = parse_llm_json(response)

    location = weather_info["weather_location"]

    api_key = os.getenv("OPENWEATHER_API_KEY")

    url = (
        "https://api.openweathermap.org/data/2.5/weather"
        f"?q={location}"
        f"&appid={api_key}"
        "&units=metric"
    )

    weather_response = requests.get(url)
    weather_data = weather_response.json()

    weather_summary = {
        "temperature": weather_data["main"]["temp"],
        "feels_like": weather_data["main"]["feels_like"],
        "humidity": weather_data["main"]["humidity"],
        "condition": weather_data["weather"][0]["description"],
        "wind_speed": weather_data["wind"]["speed"]
    }

    return {
        "weather_data": weather_summary
    }

#node3 for event agent

def event_node(state: TrafficState):

    today = datetime.now().strftime("%Y-%m-%d")

    prompt = (
    load_prompt("prompts/event_prompt.txt")
    .replace("{query}", state["query"])
    .replace("{planner_output}", str(state["planner_output"]))
    .replace("{today}", today)
)

    response = model1.invoke(prompt)

    event_info = parse_llm_json(response)

    location = event_info["location"]
    event_date = event_info["event_date"]

    api_key = os.getenv("TICKETMASTER_API_KEY")

    url = (
        "https://app.ticketmaster.com/discovery/v2/events.json"
        f"?keyword={location}"
        f"&startDateTime={event_date}T00:00:00Z"
        f"&apikey={api_key}"
    )

    api_response = requests.get(url)

    if api_response.status_code != 200:
        return {
            "event_data": [
                {
                    "message": f"Ticketmaster API error ({api_response.status_code})"
                }
            ]
        }

    event_data = api_response.json()

    events = []

    for event in event_data.get("_embedded", {}).get("events", [])[:5]:

        events.append(
            {
                "name": event.get("name", "Unknown Event"),
                "date": (
                    event.get("dates", {})
                    .get("start", {})
                    .get("localDate", "Unknown Date")
                ),
                "venue": (
                    event.get("_embedded", {})
                    .get("venues", [{}])[0]
                    .get("name", "Unknown Venue")
                )
            }
        )

    if not events:

        events = [
            {
                "message": f"No major events found near {location} on {event_date}"
            }
        ]

    return {
        "event_data": events
    }

#node4 for traffic agent

def traffic_node(state:TrafficState):

    prompt = (
    load_prompt("prompts/traffic_prompt.txt")
    .replace("{query}", state["query"])
    .replace("{planner_output}", str(state["planner_output"]))
)
        
    response = model1.invoke(prompt)

    traffic_info = parse_llm_json(response)

    location = traffic_info["traffic_location"]

    # Geocoding using TomTom

    geocode_url = (
        "https://api.tomtom.com/search/2/geocode/"
        f"{location}.json"
        f"?key={os.getenv('TOMTOM_API_KEY')}"
    )

    geocode_response = requests.get(geocode_url).json()

    results = geocode_response.get("results", [])

    if not results:
        return {
            "traffic_data": {
                "error": "Location not found"
            }
        }

    lat = results[0]["position"]["lat"]
    lon = results[0]["position"]["lon"]

    traffic_url = (
        "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
        f"?key={os.getenv('TOMTOM_API_KEY')}"
        f"&point={lat},{lon}"
    )

    traffic_response = requests.get(traffic_url).json()

    flow = traffic_response["flowSegmentData"]

    traffic_summary = {
        "current_speed": flow["currentSpeed"],
        "free_flow_speed": flow["freeFlowSpeed"],
        "current_travel_time": flow["currentTravelTime"],
        "free_flow_travel_time": flow["freeFlowTravelTime"],
        "road_closure": flow["roadClosure"]
    }

    return {
        "traffic_data": traffic_summary
    }

#node5 for reasoning everything from the 3 parallel agents

def reasoner_node(state:TrafficState):

    prompt = (
    load_prompt("prompts/reasoner_prompt.txt")
    .replace("{query}", state["query"])
    .replace("{traffic_data}", str(state.get("traffic_data", "Not Available")))
    .replace("{weather_data}", str(state.get("weather_data", "Not Available")))
    .replace("{event_data}", str(state.get("event_data", "Not Available")))
)
        
    response = model1.invoke(prompt)

    return {
        "answer": response.content
    }

#creating graph and adding nodes

graph = StateGraph(TrafficState)
graph.add_node("planner", planner_node)
graph.add_node("traffic_agent", traffic_node)
graph.add_node("weather_agent", weather_node)
graph.add_node("event_agent", event_node)
graph.add_node("resoner", reasoner_node)

#adding all edges 

graph.add_edge(START, "planner")

graph.add_conditional_edges(
    "planner",
    router,
    {
        "traffic": "traffic_agent",
        "weather": "weather_agent",
        "events": "event_agent"
    }
)

graph.add_edge("traffic_agent", "resoner")
graph.add_edge("weather_agent", "resoner")
graph.add_edge("event_agent", "resoner")

graph.add_edge("resoner", END)

#compile and run

workflow = graph.compile()

query = input("Ask: ")

result = workflow.invoke(
    {
        "query": query
    }
)

print(result["answer"])