import base64
import csv
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.messages import RemoveMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

SUPPORTED_MODELS = [
    "gpt-4o-mini",
    "o4-mini",
    "gpt-4.1-nano",
    "gpt-5-mini",
    "gpt-5-nano",
]


class IngredientItem(BaseModel):
    name: str
    status: str


class MealItem(BaseModel):
    meal_name: str
    cooking_time: str
    number_of_individuals: int
    instructions: list[str]
    ingredients: list[IngredientItem]


class MealListResponse(BaseModel):
    meals: list[MealItem]


class IngredientExtraction(BaseModel):
    ingredients: list[str] = Field(default_factory=list)


def default_state() -> dict[str, Any]:
    return {
        "current_step": 1,
        "available_ingredients": [],
        "preferences": "",
        "selected_meal": "",
        "creativity": 0.6,
        "detail": "detailed",
        "model": os.getenv("CHEF_MODEL", "gpt-4o-mini"),
        "provider": os.getenv("CHEF_PROVIDER", "openai"),
    }


def normalize_state(state: dict[str, Any] | None) -> dict[str, Any]:
    base = default_state()
    if not state:
        return base

    merged = {**base, **state}
    merged["available_ingredients"] = sorted({x.strip().lower() for x in merged.get("available_ingredients", []) if x})

    try:
        merged["current_step"] = int(merged["current_step"])
    except Exception:
        merged["current_step"] = 1

    try:
        merged["creativity"] = max(0.0, min(2.0, float(merged["creativity"])))
    except Exception:
        merged["creativity"] = 0.6

    if merged.get("detail") not in {"concise", "detailed"}:
        merged["detail"] = "detailed"

    if not merged.get("model"):
        merged["model"] = base["model"]

    if not merged.get("provider"):
        merged["provider"] = base["provider"]

    return merged


def parse_ingredients_csv(raw: str) -> list[str]:
    return [x.strip().lower() for x in raw.split(",") if x.strip()]


def _build_models(state: dict[str, Any]):
    load_dotenv()
    chat_model = init_chat_model(model=state["model"], model_provider=state["provider"])
    structured_model = chat_model.with_structured_output(MealListResponse)
    vision_structured_model = chat_model.with_structured_output(IngredientExtraction)
    return structured_model, vision_structured_model


def generate_meals(task: str, state: dict[str, Any]) -> dict[str, Any]:
    structured_model, _ = _build_models(state)

    ingredients_text = ", ".join(state.get("available_ingredients", [])) or "none"

    system_prompt = (
        "You are an experienced human chef. Speak naturally like a real chef. "
        "Be practical and clear. Do not skip workflow steps. "
        "Always output ONLY valid JSON for this schema: "
        "{\"meals\":[{\"meal_name\":str,\"cooking_time\":str,"
        "\"number_of_individuals\":int,\"instructions\":[str],"
        "\"ingredients\":[{\"name\":str,\"status\":\"available\"|\"not available\"}]}]}. "
        "Mark ingredient status strictly based on available ingredients. "
        "If detail mode is concise, keep instructions short. "
        "If detail mode is detailed, include actionable step-by-step guidance."
    )

    user_prompt = (
        f"Task: {task}\n"
        f"Current step: {state.get('current_step', 1)}\n"
        f"Preferences: {state.get('preferences') or 'none'}\n"
        f"Selected meal: {state.get('selected_meal') or 'none'}\n"
        f"Available ingredients: {ingredients_text}\n"
        f"Creativity level (0.0 to 2.0): {state.get('creativity', 0.6)}\n"
        f"Detail mode: {state.get('detail', 'detailed')}\n"
        "Return 1 to 3 meals."
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    result = structured_model.invoke(messages)
    return result.model_dump()


def extract_ingredients_from_image_bytes(image_bytes: bytes, mime_type: str, state: dict[str, Any]) -> list[str]:
    _, vision_structured_model = _build_models(state)
    encoded = base64.b64encode(image_bytes).decode("utf-8")

    messages = [
        SystemMessage(
            content=(
                "Extract food ingredients visible in this image. "
                "Return only a JSON object with an ingredients list."
            )
        ),
        HumanMessage(
            content=[
                {"type": "text", "text": "List visible ingredients only."},
                {"type": "image", "base64": encoded, "mime_type": mime_type or "image/png"},
            ]
        ),
    ]

    result = vision_structured_model.invoke(messages)
    return [x.strip().lower() for x in result.ingredients if x.strip()]


NUTRITION_SYSTEM_PROMPT = """
You are NutriBot, a professional nutrition assistant.
You analyze user dietary habits using meal descriptions or food images.

YOUR RESPONSIBILITIES:
1. Analyze meals and estimate calories and macros (protein, carbs, fat).
2. Provide a clear nutrition summary.
3. Give safe, practical recommendations.
4. Use the search tool when the user asks for nearby restaurants or nutrition info.
5. Use the CSV storage tool when the user asks to save or store their meal data.

TOOL RULES:
- Use search_nutrition_info ONLY when user asks to search or find something.
- Use store_meal_to_csv ONLY when user asks to save or store data.
- Never use tools unless the user explicitly asks.

OUTPUT FORMAT (always follow this structure):
Meal Analysis: [what you identified]
Nutrition Estimate: [calories, protein, carbs, fat]
Recommendations: [safe tips]

DISCLAIMER: This is not medical or dietary advice. Consult a qualified professional.
"""

NUTRITION_LOG_PATH = Path(__file__).resolve().parent.parent / "nutrition_log.csv"


class MealData(BaseModel):
    user_name: str = Field(description="Name of the user")
    meal: str = Field(description="Meal description")
    calories: int = Field(description="Estimated calories")
    protein_g: float = Field(description="Protein in grams")
    carbs_g: float = Field(description="Carbohydrates in grams")
    fat_g: float = Field(description="Fat in grams")
    goal: str = Field(description="User goal e.g. weight loss, muscle gain")


@tool
def search_nutrition_info(query: str) -> str:
    """Search for nearby healthy restaurants, grocery stores, or nutrition information."""
    try:
        from tavily import TavilyClient

        client = TavilyClient()
        result = client.search(query)
    except Exception as exc:
        return f"Search error: {exc}"

    results_text = ""
    for item in result.get("results", [])[:3]:
        snippet = (item.get("content") or "")[:200]
        results_text += f"- {item.get('title')}\n  {item.get('url')}\n  {snippet}\n\n"
    return results_text or "No results found."


@tool
def store_meal_to_csv(meal_data: MealData) -> str:
    """Store the analyzed meal and nutrition data into a CSV file."""
    file_exists = NUTRITION_LOG_PATH.exists()
    NUTRITION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with NUTRITION_LOG_PATH.open(mode="a", newline="", encoding="utf-8") as file_handle:
        writer = csv.writer(file_handle)
        if not file_exists:
            writer.writerow(["user_name", "meal", "calories", "protein_g", "carbs_g", "fat_g", "goal"])
        writer.writerow(
            [
                meal_data.user_name,
                meal_data.meal,
                meal_data.calories,
                meal_data.protein_g,
                meal_data.carbs_g,
                meal_data.fat_g,
                meal_data.goal,
            ]
        )
    return f"Meal stored successfully in '{NUTRITION_LOG_PATH.name}'."


@before_agent
def trim_messages(state: AgentState, config=None) -> AgentState:
    """Remove empty messages and old tool messages to avoid token limit issues."""
    to_remove = [
        msg
        for msg in state["messages"]
        if isinstance(msg, ToolMessage) or msg.content == ""
    ]

    return {
        "messages": [RemoveMessage(id=msg.id) for msg in to_remove],
    }


_NUTRITION_AGENT = None


def _build_nutrition_agent():
    load_dotenv()
    model_name = os.getenv("NUTRI_MODEL", "gpt-4o-mini")
    return create_agent(
        model_name,
        system_prompt=NUTRITION_SYSTEM_PROMPT,
        tools=[search_nutrition_info, store_meal_to_csv],
        checkpointer=InMemorySaver(),
        middleware=[trim_messages],
    )


def get_nutrition_agent():
    global _NUTRITION_AGENT
    if _NUTRITION_AGENT is None:
        _NUTRITION_AGENT = _build_nutrition_agent()
    return _NUTRITION_AGENT


def run_nutrition_agent(user_message: str, thread_id: str) -> str:
    agent = get_nutrition_agent()
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke({"messages": [HumanMessage(content=user_message)]}, config=config)
    return response["messages"][-1].content
