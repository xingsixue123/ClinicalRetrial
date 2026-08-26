from LLM_Agent import LLMAgent, LOGGER
import logging

# Setup logging level
LOGGER.setLevel(logging.INFO)

# Initialize agent
agent = LLMAgent(
    model="gpt-4o-mini",
    temperature=0.7,
    system_prompt="You are a helpful AI assistant.",
    max_iterations=5
)

# Simple chat
response = agent.chat("What is the capital of France?")
print(f"Assistant: {response}")

