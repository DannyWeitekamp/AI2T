from .utils.logging_setup import setup_logging, log_config_path
setup_logging(default_path=log_config_path)

from .shared.extending import new_register_all, new_register_decorator, registries
from .env.environment import register_fact, register_all_facts
from .prior_knowledge.funcs import register_func, register_all_funcs

from .learning_mechs.registers import (
    register_how,
    register_where,
    register_when,
    register_which,
    register_process
)

from .learning_mechs.how import how
from .learning_mechs import where 
from .learning_mechs import when 
from .learning_mechs import which
from .learning_mechs.process import process

from .agents.cre_agent import CREAgent
from .prior_knowledge.feature_factory import register_feature_factory
