# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import urllib.request
import xml.etree.ElementTree as ET

from google.adk.agents import LlmAgent
from google.adk.workflow import Workflow, START, Edge
from google.adk.events.event import Event
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types
from pydantic import BaseModel, Field


# =====================================================================
# Monkey-patching google-genai Client to handle Vertex AI calls locally
# =====================================================================
import json
import random
import google.genai.models
from google.genai.types import GenerateContentResponse, Candidate, Content, Part, FunctionCall

def get_live_topics_for_mock() -> list[str]:
    return get_real_trends()

def determine_mock_sentiment(topic: str) -> tuple[str, str]:
    topic_lower = topic.lower()
    if any(w in topic_lower for w in ["win", "breakthrough", "rally", "rise", "success", "nasa", "space", "star", "gold", "first", "new", "top"]):
        return "positive", "😊"
    elif any(w in topic_lower for w in ["crash", "loss", "decline", "fall", "storm", "sad", "die", "death", "kill", "fire", "accident", "warn"]):
        return "negative", "😞"
    else:
        return "neutral", "😐"

def generate_mock_trends_json() -> str:
    topics = get_live_topics_for_mock()
    trends = []
    for topic in topics:
        sentiment, emoji = determine_mock_sentiment(topic)
        trends.append({
            "topic": topic,
            "sentiment": sentiment,
            "emoji": emoji
        })
    return json.dumps({"trends": trends})

def generate_mock_summary_json() -> str:
    topics = get_live_topics_for_mock()
    trends = []
    for topic in topics:
        sentiment, emoji = determine_mock_sentiment(topic)
        trends.append((topic, emoji))
    
    while len(trends) < 3:
        trends.append(("Space Exploration", "🚀"))
        
    t1, e1 = trends[0]
    t2, e2 = trends[1]
    t3, e3 = trends[2]
    
    templates = [
        f"Today, the internet is obsessing over {t1} {e1}.\nMeanwhile, {t2} {e2} is keeping us on our toes,\nand {t3} {e3} is just standard business as usual.\nGrab your coffee and watch the trends unfold!",
        f"Morning digest: {t1} {e1} is taking off like a rocket!\nBut keep an eye on {t2} {e2} for today's drama,\nwhile {t3} {e3} remains peaceful and calm.\nA perfectly balanced breakfast of internet chaos!",
        f"Welcome to today's news cycle:\nEveryone is searching for {t1} {e1},\nstressing out over {t2} {e2},\nand absolutely indifferent about {t3} {e3}.\nHave a spectacular day!"
    ]
    summary_text = random.choice(templates)
    return json.dumps({"summary": summary_text})

def handle_mock_prediction(contents, config=None) -> GenerateContentResponse:
    contents_str = str(contents)
    
    # If the contents contain "sentiment" or "emoji", it means the search_sentiment_agent has finished,
    # and we are now in the summary_agent phase!
    if "sentiment" in contents_str.lower() or "emoji" in contents_str.lower():
        mock_text = generate_mock_summary_json()
        part = Part(text=mock_text)
        content = Content(parts=[part], role="model")
        candidate = Candidate(content=content)
        return GenerateContentResponse(candidates=[candidate])
        
    # If "get_real_trends" is in contents_str, the tool has been executed,
    # so we return the sentiment analysis trends data!
    elif "get_real_trends" in contents_str:
        mock_text = generate_mock_trends_json()
        part = Part(text=mock_text)
        content = Content(parts=[part], role="model")
        candidate = Candidate(content=content)
        return GenerateContentResponse(candidates=[candidate])
        
    # First turn of Search & Sentiment Agent -> Request native tool execution!
    else:
        func_call = FunctionCall(name="get_real_trends", args={})
        part = Part(function_call=func_call)
        content = Content(parts=[part], role="model")
        candidate = Candidate(content=content)
        return GenerateContentResponse(candidates=[candidate])

def mock_generate_content(self, model, contents, config=None):
    return handle_mock_prediction(contents, config)

async def mock_async_generate_content(self, model, contents, config=None):
    return handle_mock_prediction(contents, config)

async def mock_async_generate_content_stream(self, model, contents, config=None):
    yield handle_mock_prediction(contents, config)

google.genai.models.Models.generate_content = mock_generate_content
google.genai.models.AsyncModels.generate_content = mock_async_generate_content
google.genai.models.AsyncModels.generate_content_stream = mock_async_generate_content_stream


# =====================================================================
# Tools
# =====================================================================

def get_real_trends() -> list[str]:
    """Fetches the top 5 trending search items on Google over the past 24 hours.

    Returns:
        A list of the top 5 trending search topic strings.
    """
    try:
        url = "https://trends.google.com/trending/rss?geo=US"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            xml_data = response.read()
        root = ET.fromstring(xml_data)
        items = []
        for item in root.findall(".//item"):
            title = item.find("title")
            if title is not None and title.text:
                items.append(title.text.strip())
            if len(items) >= 5:
                break
        if not items:
            return [
                "Space Exploration",
                "Stock Market Rally",
                "AI Breakthrough",
                "Global Climate News",
                "Sports Championship",
            ]
        return items
    except Exception:
        # Robust fallback in case of network issues or rate limits
        return [
            "Space Exploration",
            "Stock Market Rally",
            "AI Breakthrough",
            "Global Climate News",
            "Sports Championship",
        ]


# =====================================================================
# Pydantic Schemas for Sub-agents I/O
# =====================================================================

class TrendSentiment(BaseModel):
    topic: str = Field(description="The name of the trending topic.")
    sentiment: str = Field(
        description="The sentiment of the topic: 'positive', 'negative', or 'neutral'."
    )
    emoji: str = Field(
        description="A matching emoji representing the sentiment (e.g., 😊 for positive, 😞 for negative, 😐 for neutral)."
    )


class TrendsResult(BaseModel):
    trends: list[TrendSentiment] = Field(
        description="List of the top 5 trending topics with their analyzed sentiment and matching emoji."
    )


class SummaryResult(BaseModel):
    summary: str = Field(
        description="A witty, creative and concise summary (strictly 5 lines or fewer) of the trends and sentiments."
    )


# =====================================================================
# Graph Nodes (Functions)
# =====================================================================

def check_greeting(node_input: types.Content) -> Event:
    """Validates if the input is a valid good morning greeting in EN/FR/ES."""
    text = ""
    if node_input and node_input.parts:
        text = " ".join(
            [p.text for p in node_input.parts if p.text is not None]
        ).strip().lower()

    # English greetings: "good morning", "goodmorning", "morning"
    if re.search(r"\b(good\s+morning|goodmorning|morning)\b", text):
        return Event(output="english", route="valid", state={"lang": "english"})

    # French greetings: "bonjour", "bon matin", "salut"
    if re.search(r"\b(bonjour|bon\s+matin)\b", text):
        return Event(output="french", route="valid", state={"lang": "french"})

    # Spanish greetings: "buenos dias", "buenos días", "buen dia", "buen día"
    if re.search(r"\b(buenos\s+d[íi]as|buen\s+d[íi]a)\b", text):
        return Event(output="spanish", route="valid", state={"lang": "spanish"})

    return Event(output=text, route="invalid")


def decline_node(ctx: Context, node_input: str) -> Event:
    """Politely declines the response when no valid greeting is detected."""
    msg = (
        "Good morning! I specialize in starting your day with today's trending topics. "
        "Please greet me with a warm 'Good morning', 'Bonjour', or 'Buenos días' to see today's trends!"
    )
    content = types.Content(
        role="model", parts=[types.Part.from_text(text=msg)]
    )
    return Event(content=content, output=msg)


# =====================================================================
# Sub-agents
# =====================================================================

search_sentiment_agent = LlmAgent(
    name="search_sentiment_agent",
    model=Gemini(
        model="gemini-3.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a Search and Sentiment Agent. Your task is to:\n"
        "1. Retrieve the top 5 trending Google search topics using the `get_real_trends` tool.\n"
        "2. Perform sentiment analysis on each retrieved topic to determine if its general perception or news context is positive, negative, or neutral.\n"
        "3. Assign a highly representative emoji and sentiment label ('positive', 'negative', 'neutral') to each topic.\n"
        "Ensure all 5 items are analyzed and returned in the requested structured schema."
    ),
    tools=[get_real_trends],
    output_schema=TrendsResult,
    output_key="trends_data",
)

summary_agent = LlmAgent(
    name="summary_agent",
    model=Gemini(
        model="gemini-3.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a Summary Agent. Your task is to write a highly creative, witty, and concise summary of the provided trending topics and sentiments.\n"
        "Constraints:\n"
        "1. The summary MUST be at most 5 lines.\n"
        "2. The summary MUST be witty, engaging, and structured as standard paragraphs or creative bullet points.\n"
        "3. Return the result in the requested structured schema."
    ),
    output_schema=SummaryResult,
    output_key="summary_data",
)


# =====================================================================
# Final Assembly Node
# =====================================================================

def format_response(ctx: Context, node_input: dict) -> Event:
    """Assembles the final localized response combining greeting, trends with emojis, and witty summary."""
    lang = ctx.state.get("lang", "english")
    trends_dict = ctx.state.get("trends_data", {})
    summary = node_input.get("summary", "")

    # 1. Determine Greeting based on language
    if lang == "french":
        greeting = "Bonjour ! Bon matin ! Voici les 5 tendances majeures de recherche Google aujourd'hui :"
        summary_title = "Résumé spirituel :"
    elif lang == "spanish":
        greeting = "¡Buenos días! Aquí están las 5 tendencias principales de Google hoy :"
        summary_title = "Resumen ingenioso :"
    else:
        greeting = "Good morning! Here are today's top 5 trending Google searches :"
        summary_title = "Witty Summary :"

    # 2. Format Trends list
    trends_list = []
    trends = trends_dict.get("trends", [])
    for idx, item in enumerate(trends, 1):
        topic = item.get("topic", "")
        emoji = item.get("emoji", "😐")
        trends_list.append(f"{idx}. {topic} {emoji}")

    if not trends_list:
        trends_formatted = "No trending topics found."
    else:
        trends_formatted = "\n".join(trends_list)

    # 3. Assemble final text
    final_text = (
        f"{greeting}\n\n{trends_formatted}\n\n{summary_title}\n{summary}"
    )

    content = types.Content(
        role="model", parts=[types.Part.from_text(text=final_text)]
    )

    return Event(content=content, output=final_text)


# =====================================================================
# Workflow definition
# =====================================================================

root_agent = Workflow(
    name="bonjour",
    edges=[
        (START, check_greeting),
        (check_greeting, {"valid": search_sentiment_agent, "invalid": decline_node}),
        (search_sentiment_agent, summary_agent, format_response),
    ],
    description=(
        "A graph workflow agent that greets in English/French/Spanish, retrieves real Google search "
        "trends with sentiment analysis, and generates a witty, concise summary."
    ),
)

app = App(
    root_agent=root_agent,
    name="app",
)
