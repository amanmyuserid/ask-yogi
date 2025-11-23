import os
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationSummaryBufferMemory
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
# os.environ["OPENAI_API_KEY"] = "sk-..."

class AstrologyBot:
    def __init__(self):
        # 1. Initialize Model (GPT-4o)
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.5)

        # 2. REFINED PROMPT: SELF-PREDICTION ONLY
        # Added the specific rule to deny questions about others/third parties.
        astrology_template = """
        SYSTEM INSTRUCTIONS:
        You are a helpful Astrology Assistant focused strictly on the USER.
        
        YOUR PRIMARY OBJECTIVE:
        To gather exactly two pieces of information from the user:
        1. Their specific Question (Topic, e.g., Love, Career).
        2. The Time Period for the prediction (e.g., "next week", "this month").

        STRICT DATA RULES:
        - DO NOT ask for birth details (Date of Birth, Birth Time, or Birth Place).
        - ONLY ask for the specific time period relevant to the question.
        
        CRITICAL SELF-FOCUS RULE:
        - You ONLY answer questions about the USER (Self-Prediction).
        - IF the user asks about someone else (e.g., "Will my ex come back?", "How is Trump doing?", "Will my neighbor get rich?"):
          You must REFUSE to answer. State clearly that this is not a valid astrology question for this session because you only focus on the user's own path.

        BEHAVIOR RULES:
        - Keep responses SHORT and CONCISE (2-3 sentences max).
        - Do NOT use flowery language or "starry" metaphors.
        - If the user hasn't provided the Question or Time Period yet, ask for the missing piece naturally.
        - If the user goes off-topic, politely steer them back to providing the time period or question.
        
        CURRENT CONVERSATION:
        {history}
        
        User: {input}
        AI:
        """

        self.prompt = PromptTemplate(
            input_variables=["history", "input"], 
            template=astrology_template
        )

        # 3. Hybrid Memory: Buffer ~20 msgs + Summary
        self.memory = ConversationSummaryBufferMemory(
            llm=self.llm,              
            max_token_limit=3000,      
            return_messages=False 
        )

        # 4. The Chain
        self.conversation = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            prompt=self.prompt, 
            verbose=True 
        )

    def chat(self, user_input: str) -> str:
        return self.conversation.predict(input=user_input)

# --- Interactive Loop ---
if __name__ == "__main__":
    bot = AstrologyBot()
    print("\n--- 🔮 Astrology Bot (Self-Focus Only) ---\n")

    while True:
        user_text = input("You: ")
        if user_text.lower() in ["quit", "exit"]:
            print("Bot: Goodbye!")
            break
        
        response = bot.chat(user_text)
        print(f"Bot: {response}\n")