from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from dotenv import load_dotenv

load_dotenv()

FLIGHTS = {
    "japan": {"price": 650, "duration_hours": 9},
    "uae": {"price": 280, "duration_hours": 4},
    "uk": {"price": 720, "duration_hours": 10},
    "turkey": {"price": 400, "duration_hours": 6},
}

HOTELS = {
    "japan": {"price_per_night": 90, "rating": 4.3},
    "uae": {"price_per_night": 60, "rating": 4.1},
    "uk": {"price_per_night": 110, "rating": 4.0},
    "turkey": {"price_per_night": 45, "rating": 4.5},
}

VISA_REQUIREMENTS = {
    "japan": "Visa required for Pakistani passport holders. Processing time: 5-7 days.",
    "uae": "Visa on arrival available for many nationalities. Check latest rules.",
    "uk": "Visa required for Pakistani passport holders. Processing time: 3 weeks.",
    "turkey": "e-Visa available online. Processing time: 1-2 days.",
}

@tool
def get_flight_price(destination: str) -> str:
    """Get round-trip flight price and duration for a destination country."""
    d = FLIGHTS.get(destination.lower())
    if not d:
        return f"No flight data for '{destination}'. Available: {', '.join(FLIGHTS)}"
    return f"Flight to {destination}: ${d['price']} round-trip, {d['duration_hours']}hr flight."

@tool
def get_hotel_price(destination: str) -> str:
    """Get average hotel price per night and rating for a destination country."""
    d = HOTELS.get(destination.lower())
    if not d:
        return f"No hotel data for '{destination}'. Available: {', '.join(HOTELS)}"
    return f"Hotel in {destination}: ${d['price_per_night']}/night, rated {d['rating']}/5."

@tool
def check_visa_requirement(destination: str) -> str:
    """Check visa requirements for a destination country."""
    d = VISA_REQUIREMENTS.get(destination.lower())
    if not d:
        return f"No visa data for '{destination}'. Available: {', '.join(VISA_REQUIREMENTS)}"
    return d


llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

agent = create_agent(
    llm,
    tools=[get_flight_price, get_hotel_price, check_visa_requirement],
    system_prompt=(
        "You are a travel planning assistant. When asked to plan a trip, "
        "use the available tools to check flights, hotels, and visa requirements, "
        "then give a clear cost breakdown and recommendation."
    ),
)


result = agent.invoke({"messages": [{"role": "user", "content": "what will cost for staying 3 days in japan hotel"}]})
print(result["messages"][-1].content)


