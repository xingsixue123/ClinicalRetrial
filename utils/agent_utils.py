from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import time
import tiktoken
import openai
import os


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logger(name: str, level=logging.INFO):
    """Setup logger with consistent formatting."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger

LOGGER = setup_logger('llm_agent')


# ============================================================================
# TOKEN COUNTER
# ============================================================================

class TokenCounter:
    """Handles token counting and cost estimation."""
    
    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            LOGGER.warning(f"Model {model} not found, using cl100k_base encoding")
            self.encoding = tiktoken.get_encoding("cl100k_base")
        
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        
        # Pricing per 1M tokens (October 2025)
        self.pricing = {
            "gpt-3.5-turbo": {"prompt": 0.50, "completion": 1.50},
            "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
            "gpt-4o": {"prompt": 2.50, "completion": 10.00},
            "gpt-4-turbo": {"prompt": 10.00, "completion": 30.00},
            "gpt-4": {"prompt": 30.00, "completion": 60.00},
        }
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.encoding.encode(text))
    
    def count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        """Count tokens in a list of messages."""
        num_tokens = 0
        for message in messages:
            num_tokens += 4  # Every message follows <im_start>{role/name}\n{content}<im_end>\n
            for key, value in message.items():
                num_tokens += self.count_tokens(str(value))
        num_tokens += 2  # Every reply is primed with <im_start>assistant
        return num_tokens
    
    def update_usage(self, prompt_tokens: int, completion_tokens: int):
        """Update token usage statistics."""
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        LOGGER.debug(f"Tokens used - Prompt: {prompt_tokens}, Completion: {completion_tokens}")
    
    def get_cost(self) -> Dict[str, float]:
        """Calculate total cost based on usage."""
        # Match model name to pricing key (handle variations)
        model_key = None
        if "gpt-4o-mini" in self.model:
            model_key = "gpt-4o-mini"
        elif "gpt-4o" in self.model:
            model_key = "gpt-4o"
        elif "gpt-4-turbo" in self.model:
            model_key = "gpt-4-turbo"
        elif "gpt-4" in self.model:
            model_key = "gpt-4"
        elif "gpt-3.5" in self.model:
            model_key = "gpt-3.5-turbo"
        else:
            LOGGER.warning(f"Unknown model {self.model}, defaulting to gpt-4o-mini pricing")
            model_key = "gpt-4o-mini"
        
        # Calculate cost (prices are per 1M tokens)
        prompt_cost = (self.total_prompt_tokens / 1_000_000) * self.pricing[model_key]["prompt"]
        completion_cost = (self.total_completion_tokens / 1_000_000) * self.pricing[model_key]["completion"]
        
        return {
            "prompt_cost": prompt_cost,
            "completion_cost": completion_cost,
            "total_cost": prompt_cost + completion_cost,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens
        }
    
    def reset(self):
        """Reset token counters."""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0


# ============================================================================
# STATE MANAGER
# ============================================================================

@dataclass
class AgentState:
    """Represents the current state of the agent."""
    messages: List[Dict[str, str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    iteration: int = 0
    max_iterations: int = 10
    
    def add_message(self, role: str, content: str):
        """Add a message to the conversation history."""
        self.messages.append({"role": role, "content": content})
        LOGGER.debug(f"Added {role} message: {content[:100]}...")
        #LOGGER.debug(f"Added {role} message: {content}...") ## full log
    
    def get_messages(self) -> List[Dict[str, str]]:
        """Get all messages."""
        return self.messages
    
    def truncate_messages(self, max_tokens: int, token_counter: TokenCounter):
        """Truncate old messages if token limit is exceeded."""
        current_tokens = token_counter.count_messages_tokens(self.messages)
        
        if current_tokens <= max_tokens:
            return
        
        LOGGER.warning(f"Messages exceed {max_tokens} tokens ({current_tokens}). Truncating...")
        
        # Keep system message and recent messages
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        
        # Remove oldest non-system messages until under limit
        while current_tokens > max_tokens and len(other_messages) > 2:
            removed = other_messages.pop(0)
            self.messages = system_messages + other_messages
            current_tokens = token_counter.count_messages_tokens(self.messages)
            LOGGER.debug(f"Removed message: {removed['content'][:50]}...")
    
    def increment_iteration(self):
        """Increment iteration counter."""
        self.iteration += 1
    
    def is_max_iterations_reached(self) -> bool:
        """Check if max iterations reached."""
        return self.iteration >= self.max_iterations


# ============================================================================
# RETRY LOGIC
# ============================================================================

class RetryHandler:
    """Handles retry logic with exponential backoff."""
    
    def __init__(self, max_retries: int = 3, base_delay: float = 1.0, max_delay: float = 60.0):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
    
    def execute_with_retry(self, func, *args, **kwargs):
        """Execute function with retry logic."""
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            
            except openai.RateLimitError as e:
                last_exception = e
                delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                LOGGER.warning(f"Rate limit hit. Retrying in {delay}s... (Attempt {attempt + 1}/{self.max_retries})")
                time.sleep(delay)
            
            except openai.APITimeoutError as e:
                last_exception = e
                delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                LOGGER.warning(f"API timeout. Retrying in {delay}s... (Attempt {attempt + 1}/{self.max_retries})")
                time.sleep(delay)
            
            except openai.APIError as e:
                last_exception = e
                delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                LOGGER.error(f"API error: {e}. Retrying in {delay}s... (Attempt {attempt + 1}/{self.max_retries})")
                time.sleep(delay)
            
            except Exception as e:
                LOGGER.error(f"Unexpected error: {e}")
                raise
        
        LOGGER.error(f"Max retries ({self.max_retries}) exceeded")
        raise last_exception





# ============================================================================
# DATACLASSES
# ============================================================================

@dataclass
class Metadata:
    to_do: str = 'to_do'


@dataclass
class Analysis:
    """Combined reasoning + planning with action type"""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    failure_analysis: str = ''  # High-level "Why did enrollment fail?"
    impact_level: str = ''  # MAJOR | MINOR | NOT_RELATED
    action_type: str = ''  # MODIFY | DELETE | ADD
    strategy: str = ''  # What to do
    confidence: float = 0.0
    metadata: Metadata = None

    def __str__(self):
        return f"""Impact Level: {self.impact_level}
Action Type: {self.action_type}
Strategy: {self.strategy}
Confidence: {self.confidence}"""


@dataclass
class Augment:
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    augment_val_li: List[Any] = field(default_factory=list)
    metadata: Metadata = None

    def __str__(self):
        return f"""Augment_li: {self.augment_val_li}"""


@dataclass
class Aspect:
    aspect_name: str = ''  # e.g., "eligibility/inclusion_criteria" OR "dosage" OR "target_primary_outcome"
    aspect_index: Optional[int] = None  # Index in the list (0, 1, 2, ...) or None for ADD or scalar fields
    original_value: str = ''  # The actual text being analyzed (empty for ADD)
    analysis: Analysis = None  # Replaces reasoning + planning
    augment: Augment = None
    aspect_type: str = 'list'  # NEW: 'list' or 'string' - type of data structure

    def get_full_key(self) -> str:
        """Generate composite key: aspect_name[index] if list, else just aspect_name"""
        if self.aspect_type == 'list' and self.aspect_index is not None:
            return f"{self.aspect_name}[{self.aspect_index}]"
        return self.aspect_name

    def __str__(self):
        header = f"Aspect: {self.get_full_key()} (type={self.aspect_type})\nOriginal Value: {self.original_value}\n"
        if self.augment is not None:
            return f"""{header}
============= Analysis =============
{self.analysis}
=====================================
============= Augment =============
{self.augment}
=====================================
"""
        elif self.analysis is not None:
            return f"""{header}
============= Analysis =============
{self.analysis}
=====================================
"""
        else:
            return header


@dataclass
class ModelConfig:
    model_name: str = ''
    model_temperature: float = 0.0


# In utils/agent_utils.py

@dataclass
class TrialContext:
    """Trial characteristics for domain reasoning"""
    phase: str = ''
    mechanism_of_action: str = ''  # Extracted from intervention
    primary_endpoint_type: str = ''  # Extracted from failure_reason
    condition_severity: str = ''  # Extracted from condition/summary
    
    def to_dict(self):
        return {
            'phase': self.phase,
            'mechanism_of_action': self.mechanism_of_action,
            'primary_endpoint_type': self.primary_endpoint_type,
            'condition_severity': self.condition_severity
        }


@dataclass
class CriterionClassification:
    """Multi-label classification with confidence scores"""
    aspect_name: str = ''
    aspect_index: Optional[int] = None
    criterion_text: str = ''
    participation_barrier_score: float = 0.0  # 0.0-1.0
    safety_exclusion_score: float = 0.0
    selection_criterion_score: float = 0.0
    enrichment_criterion_score: float = 0.0
    primary_category: str = ''  # Highest score category
    reasoning: str = ''
    
    def to_dict(self):
        return {
            'aspect_name': self.aspect_name,
            'aspect_index': self.aspect_index,
            'criterion_text': self.criterion_text,
            'participation_barrier_score': self.participation_barrier_score,
            'safety_exclusion_score': self.safety_exclusion_score,
            'selection_criterion_score': self.selection_criterion_score,
            'enrichment_criterion_score': self.enrichment_criterion_score,
            'primary_category': self.primary_category,
            'reasoning': self.reasoning
        }


@dataclass
class TradeOffAnalysis:
    """Trade-off analysis for each potential modification"""
    aspect_name: str = ''
    aspect_index: Optional[int] = None
    enrollment_impact: str = ''  # '--', '-', '0', '+', '++'
    efficacy_signal_impact: str = ''
    safety_risk_impact: str = ''
    mechanism_alignment: str = ''  # 'ALIGNED', 'NEUTRAL', 'MISALIGNED'
    net_recommendation: str = ''  # 'DELETE', 'KEEP', 'MODIFY', 'ADD'
    confidence: float = 0.0
    reasoning: str = ''
    
    def to_dict(self):
        return {
            'aspect_name': self.aspect_name,
            'aspect_index': self.aspect_index,
            'enrollment_impact': self.enrollment_impact,
            'efficacy_signal_impact': self.efficacy_signal_impact,
            'safety_risk_impact': self.safety_risk_impact,
            'mechanism_alignment': self.mechanism_alignment,
            'net_recommendation': self.net_recommendation,
            'confidence': self.confidence,
            'reasoning': self.reasoning
        }


@dataclass
class ReActReasoning:
    """Complete ReAct reasoning chain"""
    step0_contextualize: str = ''  # Trial context extraction
    step1_classification: List[CriterionClassification] = field(default_factory=list)
    step2_mechanism_alignment: str = ''  # Mechanism check
    step3_tradeoff_analysis: List[TradeOffAnalysis] = field(default_factory=list)
    step4_prioritization: str = ''  # Prioritization with constraints
    step5_synthesis: str = ''  # Final synthesis
    
    def to_dict(self):
        return {
            'step0_contextualize': self.step0_contextualize,
            'step1_classification': [c.to_dict() for c in self.step1_classification],
            'step2_mechanism_alignment': self.step2_mechanism_alignment,
            'step3_tradeoff_analysis': [t.to_dict() for t in self.step3_tradeoff_analysis],
            'step4_prioritization': self.step4_prioritization,
            'step5_synthesis': self.step5_synthesis
        }


@dataclass
class ReTrialChain:
    trial_data: Dict[Any, Any] = field(default_factory=dict)
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    model_config: ModelConfig = None
    trial_context: TrialContext = None  # NEW
    react_reasoning: ReActReasoning = None  # NEW
    failure_analysis: str = ''  # Now populated from step5_synthesis
    aspect_li: List[Aspect] = field(default_factory=list)

    def to_dict(self):
        aspect_li = []
        for aspect in self.aspect_li:
            aspect_dict = {
                'aspect_name': aspect.aspect_name,
                'aspect_index': aspect.aspect_index,
                'original_value': aspect.original_value,
                'aspect_type': aspect.aspect_type,  # NEW: include aspect_type
                'analysis': {
                    'timestamp': aspect.analysis.timestamp,
                    'failure_analysis': aspect.analysis.failure_analysis,
                    'impact_level': aspect.analysis.impact_level,
                    'action_type': aspect.analysis.action_type,
                    'strategy': aspect.analysis.strategy,
                    'confidence': aspect.analysis.confidence,
                    'metadata': aspect.analysis.metadata.to_do if aspect.analysis.metadata else None
                } if aspect.analysis else None,
                'augment': {
                    'timestamp': aspect.augment.timestamp,
                    'augment_val_li': aspect.augment.augment_val_li,
                    'metadata': aspect.augment.metadata.to_do if aspect.augment.metadata else None
                } if aspect.augment else None
            }
            aspect_li.append(aspect_dict)
        
        return {
            'trial_data': self.trial_data,
            'model_config': {
                'model_name': self.model_config.model_name,
                'model_temperature': self.model_config.model_temperature
            } if self.model_config else None,
            'trial_context': self.trial_context.to_dict() if self.trial_context else None,
            'react_reasoning': self.react_reasoning.to_dict() if self.react_reasoning else None,
            'failure_analysis': self.failure_analysis,
            'aspect_li': aspect_li
        }

    def to_json(self, dic=None, path='./results'):
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        nct_id = self.trial_data.get('nct_id', 'UNKNOWN')
        path += f'/{nct_id}_reasoning_chain.json'
        if dic is None:
            dic = self.to_dict()
        with open(path, "w") as f:
            json.dump(dic, f, indent=4)


# ============================================================================
# TASK CONFIGURATIONS - NEW SECTION
# ============================================================================

@dataclass
class AspectConfig:
    """Configuration for a single aspect"""
    aspect_name: str
    aspect_type: str  # 'list' or 'string'
    supports_delete: bool
    supports_modify: bool
    supports_add: bool
    csv_key: str  # Key in trial_data dict
    
    def __repr__(self):
        return f"AspectConfig({self.aspect_name}, type={self.aspect_type})"


@dataclass
class TaskConfig:
    """Configuration for task-specific processing"""
    task_name: str  # "enrollment", "safety", "efficacy"
    modifiable_aspects: List[AspectConfig]
    read_only_aspects: List[str] = field(default_factory=list)  # Additional context (e.g., adverse_events)
    
    def get_aspect_config(self, aspect_name: str) -> Optional[AspectConfig]:
        """Get config for a specific aspect"""
        for config in self.modifiable_aspects:
            if config.aspect_name == aspect_name:
                return config
        return None
    
    def is_modifiable(self, aspect_name: str) -> bool:
        """Check if aspect can be modified in this task"""
        return any(c.aspect_name == aspect_name for c in self.modifiable_aspects)
    
    def __repr__(self):
        return f"TaskConfig({self.task_name}, {len(self.modifiable_aspects)} aspects)"


# ============================================================================
# PREDEFINED TASK CONFIGURATIONS
# ============================================================================

# ENROLLMENT TASK - Only eligibility criteria (UNCHANGED)
ENROLLMENT_CONFIG = TaskConfig(
    task_name="enrollment",
    modifiable_aspects=[
        AspectConfig(
            aspect_name="eligibility/inclusion_criteria",
            aspect_type="list",
            supports_delete=True,
            supports_modify=True,
            supports_add=True,
            csv_key="eligibility/inclusion_criteria"
        ),
        AspectConfig(
            aspect_name="eligibility/exclusion_criteria",
            aspect_type="list",
            supports_delete=True,
            supports_modify=True,
            supports_add=True,
            csv_key="eligibility/exclusion_criteria"
        )
    ],
    read_only_aspects=[]
)

# SAFETY TASK - Eligibility + dosage, reads adverse_events
SAFETY_CONFIG = TaskConfig(
    task_name="safety",
    modifiable_aspects=[
        AspectConfig(
            aspect_name="eligibility/inclusion_criteria",
            aspect_type="list",
            supports_delete=True,
            supports_modify=True,
            supports_add=True,
            csv_key="eligibility/inclusion_criteria"
        ),
        AspectConfig(
            aspect_name="eligibility/exclusion_criteria",
            aspect_type="list",
            supports_delete=True,
            supports_modify=True,
            supports_add=True,
            csv_key="eligibility/exclusion_criteria"
        ),
        AspectConfig(
            aspect_name="dosage",
            aspect_type="string",
            supports_delete=False,  # Can't delete dosage
            supports_modify=True,
            supports_add=False,  # Can't add to scalar
            csv_key="dosage"
        ),
        AspectConfig(
            aspect_name="target_primary_outcome",
            aspect_type="string",
            supports_delete=False,
            supports_modify=True,
            supports_add=False,
            csv_key="target_primary_outcome"
        )
    ],
    read_only_aspects=["adverse_events"]  # Read for context, don't modify
)

# EFFICACY TASK - Eligibility + dosage + primary outcome
EFFICACY_CONFIG = TaskConfig(
    task_name="efficacy",
    modifiable_aspects=[
        AspectConfig(
            aspect_name="eligibility/inclusion_criteria",
            aspect_type="list",
            supports_delete=True,
            supports_modify=True,
            supports_add=True,
            csv_key="eligibility/inclusion_criteria"
        ),
        AspectConfig(
            aspect_name="eligibility/exclusion_criteria",
            aspect_type="list",
            supports_delete=True,
            supports_modify=True,
            supports_add=True,
            csv_key="eligibility/exclusion_criteria"
        ),
        AspectConfig(
            aspect_name="dosage",
            aspect_type="string",
            supports_delete=False,
            supports_modify=True,
            supports_add=False,
            csv_key="dosage"
        ),
        AspectConfig(
            aspect_name="target_primary_outcome",
            aspect_type="string",
            supports_delete=False,
            supports_modify=True,
            supports_add=False,
            csv_key="target_primary_outcome"
        )
    ],
    read_only_aspects=[]
)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_task_config(task_type: str) -> TaskConfig:
    """Get configuration for a task type"""
    configs = {
        'enrollment': ENROLLMENT_CONFIG,
        'safety': SAFETY_CONFIG,
        'efficacy': EFFICACY_CONFIG
    }
    
    if task_type not in configs:
        raise ValueError(f"Unknown task_type: {task_type}. Must be one of {list(configs.keys())}")
    
    return configs[task_type]


def extract_aspect_value(trial_data: Dict, aspect_config: AspectConfig, index: Optional[int] = None) -> str:
    """
    Extract value for an aspect from trial_data.
    
    Args:
        trial_data: Trial data dictionary
        aspect_config: Configuration for the aspect
        index: Index for list-type aspects (None for string-type or ADD actions)
    
    Returns:
        Original value as string
    """
    csv_key = aspect_config.csv_key
    
    if aspect_config.aspect_type == 'list':
        # List aspect (e.g., eligibility criteria)
        criteria_list = trial_data.get(csv_key, [])
        
        if index is None:
            return "N/A"  # ADD action
        
        if index < len(criteria_list):
            return criteria_list[index]
        else:
            return ""  # Invalid index
    
    else:  # string
        # String aspect (e.g., dosage, target_primary_outcome)
        return trial_data.get(csv_key, "")


def validate_aspect_index(trial_data: Dict, aspect_config: AspectConfig, index: Optional[int]) -> bool:
    """
    Validate that an aspect index is valid.
    
    Args:
        trial_data: Trial data dictionary
        aspect_config: Configuration for the aspect
        index: Index to validate (None for string-type aspects)
    
    Returns:
        True if valid, False otherwise
    """
    if aspect_config.aspect_type == 'string':
        # String aspects should have index=None
        return index is None
    
    else:  # list
        # None is valid for ADD actions
        if index is None:
            return True
        
        # Check bounds
        criteria_list = trial_data.get(aspect_config.csv_key, [])
        return 0 <= index < len(criteria_list)


def is_action_supported(aspect_config: AspectConfig, action_type: str) -> bool:
    """
    Check if an action type is supported for an aspect.
    
    Args:
        aspect_config: Configuration for the aspect
        action_type: 'DELETE', 'MODIFY', or 'ADD'
    
    Returns:
        True if supported, False otherwise
    """
    if action_type == 'DELETE':
        return aspect_config.supports_delete
    elif action_type == 'MODIFY':
        return aspect_config.supports_modify
    elif action_type == 'ADD':
        return aspect_config.supports_add
    else:
        return False