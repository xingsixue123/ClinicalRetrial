from typing import List, Dict, Any, Optional
from openai import OpenAI
import os
import sys

client = OpenAI()

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)


from utils.agent_utils import LOGGER, TokenCounter, RetryHandler, AgentState


# ============================================================================
# LLM AGENT
# ============================================================================

class LLMAgent:
    """Main LLM Agent with OpenAI integration."""
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 8000,
        system_prompt: Optional[str] = None,
        max_context_tokens: int = 16000,
        max_iterations: int = 10
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_context_tokens = max_context_tokens
        
        # Initialize components
        self.token_counter = TokenCounter(model)
        self.retry_handler = RetryHandler()
        self.state = AgentState(max_iterations=max_iterations)
        
        # Add system prompt if provided
        if system_prompt:
            self.state.add_message("system", system_prompt)
        
        LOGGER.info(f"Initialized LLMAgent with model: {model}")
    
    def _call_openai(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Make API call to OpenAI with retry logic."""
        LOGGER.info(f"Calling OpenAI API with {len(messages)} messages")
        
        def api_call():
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            return response
        
        response = self.retry_handler.execute_with_retry(api_call)
        
        # Update token usage
        self.token_counter.update_usage(
            response.usage.prompt_tokens,
            response.usage.completion_tokens
        )
        
        return response
    
    def chat(self, user_message: str) -> str:
        """Send a message and get a response."""
        # Add user message
        self.state.add_message("user", user_message)
        
        # Truncate if needed
        self.state.truncate_messages(self.max_context_tokens, self.token_counter)
        
        # Make API call
        response = self._call_openai(self.state.get_messages())
        
        # Extract assistant response
        assistant_message = response.choices[0].message.content
        self.state.add_message("assistant", assistant_message)
        
        #LOGGER.info(f"Received response: {assistant_message[:100]}...")
        LOGGER.info(f"Received response: {assistant_message}...")
        
        return assistant_message
    
    
    
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get agent statistics."""
        cost_info = self.token_counter.get_cost()
        return {
            "iterations": self.state.iteration,
            "messages_count": len(self.state.messages),
            **cost_info
        }
    
    def reset(self, keep_system_prompt: bool = True):
        """Reset agent state."""
        LOGGER.info("Resetting agent state")
        
        if keep_system_prompt:
            system_messages = [m for m in self.state.messages if m["role"] == "system"]
            self.state = AgentState(max_iterations=self.state.max_iterations)
            self.state.messages = system_messages
        else:
            self.state = AgentState(max_iterations=self.state.max_iterations)
        
        self.token_counter.reset()


