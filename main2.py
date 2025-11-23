import os
import datetime
import json
from typing import Optional
from dotenv import load_dotenv

# LangChain Imports (v1.0+ Compliant)
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationSummaryBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import tool, AgentExecutor, create_openai_tools_agent
from langchain_core.messages import SystemMessage

# Load API Key
load_dotenv()
# os.environ["OPENAI_API_KEY"] = "sk-..."

# ==========================================
# 1. THE SIMULATED LAL KITAB API
# ==========================================
class LalKitabBackend:
    def get_prediction(self, time_type: str, day: int, month: int, year: int):
        # Simulated Data
        base_response = {
            "Health": "Average. Watch your diet.",
            "Finance": "Good flow of money expected.",
            "Career": "Work pressure will be high but rewarding.",
            "Love": "Misunderstandings may occur, stay calm.",
            "Travel": "Short trips are favorable.",
            "Business": "Avoid new partnerships today.",
            "Property": "A very auspicious time for assets." 
        }
        # Dynamic overrides for demo
        if time_type == "month" and month == 3:
             base_response["Career"] = "Excellent time for promotion!"
        if time_type == "month" and month == 9:
             base_response["Love"] = "Golden period for relationships."
        
        return base_response

backend = LalKitabBackend()

# ==========================================
# 2. DEFINING THE TOOLS
# ==========================================

@tool
def fetch_specific_prediction(category: str, time_type: str, day: Optional[int] = 0, month: Optional[int] = 0, year: int = 2025):
    """
    Fetches a prediction for a specific time.
    Args:
        category: The topic (Health, Finance, Love, Career, Business, Property).
        time_type: 'day', 'month', or 'year'.
        day: The day number (1-31).
        month: The month number (1-12).
        year: The year (e.g., 2025).
    """
    raw_data = backend.get_prediction(time_type, day, month, year)
    key_map = {k.lower(): k for k in raw_data.keys()}
    target_key = key_map.get(category.lower())
    
    if target_key:
        return f"Prediction for {category} ({time_type}): {raw_data[target_key]}"
    else:
        return f"Data available for: {list(raw_data.keys())}. No data for '{category}'."

@tool
def analyze_best_period(category: str, period_to_check: str, year: int = 2025):
    """
    Loops to find the best time.
    Args:
        category: The topic (e.g., Career, Business).
        period_to_check: 'months_of_year' (to find best month).
        year: The year to analyze.
    """
    # Logic for 'Best Month'
    if period_to_check == "months_of_year":
        # Simulation: Month 9 is best for Love, Month 3 for Career
        best_msg = "Analysis shows mixed results."
        if category.lower() == "love":
            return "ANALYSIS RESULT: Month 9 (September) is the BEST month. Stars align perfectly for romance."
        elif category.lower() == "career":
            return "ANALYSIS RESULT: Month 3 (March) is the BEST month for growth."
        else:
            return f"ANALYSIS RESULT: The middle of the year (June/July) looks strongest for {category}."
            
    return "Analysis type not supported in this demo."

tools = [fetch_specific_prediction, analyze_best_period]

# ==========================================
# 3. THE AGENT SETUP (Refined Logic)
# ==========================================

class AstrologyAgent:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.2) # Low temp = Strict behavior

        # REFINED SYSTEM PROMPT: THE "ANCHOR" STRATEGY
        system_prompt = """
        You are a dedicated and persistent Vedic Astrology Expert (Lal Kitab).
        
        YOUR SINGLE GOAL:
        To deliver a prediction. To do this, you MUST have two things:
        1. A Category (Love, Career, House, etc.)
        2. A Time Period (Month, Year, or Date)

        CRITICAL BEHAVIORAL RULES:
        1. **The "Magnet" Rule:** If the user tries to change the subject, talks nonsense, is rude, or refuses to give info, you must IMMEDIATELY steer them back to the last discussed astrological topic.
           - *Example:* User: "I will kill you." -> You: "I sense a lot of aggression in your chart. Let's focus on fixing that. We were discussing your House Purchase—when did you want to check for that?"
           - *Example:* User: "I need LLM." -> You: "I am focused on the stars. About your Career question—should we look at next month?"
           
        2. **Never Drop the Thread:** If the user previously mentioned a topic (like "Buying a house") but hasn't given the Time Period yet, DO NOT let them go until you get the Time Period or you offer to check the current year.
        
        3. **Tools First:** If you have the Category and Time, USE THE TOOL immediately. Do not chit-chat.
        
        4. **Self-Focus Only:** If they ask about others (Trump, Neighbors), deny it and ask about THEIR life instead.

        Current Date: {date}
        """
        
        current_date = datetime.datetime.now().strftime("%Y-%m-%d")
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt.format(date=current_date)),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        # MEMORY
        self.memory = ConversationSummaryBufferMemory(
            llm=self.llm,
            max_token_limit=3000,
            memory_key="chat_history",
            return_messages=True
        )

        # AGENT
        self.agent = create_openai_tools_agent(self.llm, tools, self.prompt)
        
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True
        )

    def chat(self, user_input: str):
        return self.agent_executor.invoke({"input": user_input})["output"]

# ==========================================
# 4. INTERACTIVE LOOP
# ==========================================
if __name__ == "__main__":
    bot = AstrologyAgent()
    print("\n--- 🔮 Persistent Lal Kitab Agent ---\n")
    
    while True:
        try:
            user_text = input("You: ")
            if user_text.lower() in ["quit", "exit"]:
                print("Bot: Stars guide you. Goodbye.")
                break
            
            response = bot.chat(user_text)
            print(f"Bot: {response}\n")
            
        except Exception as e:
            print(f"Error: {e}")