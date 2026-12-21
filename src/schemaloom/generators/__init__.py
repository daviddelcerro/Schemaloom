"""Generation layer: structural (deterministic) and semantic (LLM) row generation.

Structural generation fills every ``faker``/``rule`` field deterministically and
leaves ``llm`` fields as ``None``; the semantic layer fills those blanks through a
single provider interface with bounded concurrency, retry, and provider fallback.
Prompt interpolation lives in one place (:func:`build_prompt`).
"""

from .context import PromptContextError, build_prompt
from .llm import (
    FieldGenerationError,
    GenerationFailure,
    HTTPProvider,
    LLMGenerationConfig,
    LLMGenerationError,
    LLMProvider,
    ProviderAttempt,
    ProviderSpec,
    ProvidersUnavailableError,
    SemanticGenerator,
)
from .structural import (
    DerivationFn,
    EmptyValueError,
    FormulaEvaluationError,
    GeneratedData,
    GeneratorConfigError,
    InvalidIdentifierError,
    NoParentRowsError,
    StructuralGenerator,
    DerivationTypeError,
    UnknownDerivationError,
    UnknownProviderError,
    UnsatisfiableConstraintError,
    derive_email,
    missing_derivations,
    register_derivation,
)

__all__ = [
    "DerivationFn",
    "EmptyValueError",
    "FieldGenerationError",
    "FormulaEvaluationError",
    "GeneratedData",
    "GenerationFailure",
    "GeneratorConfigError",
    "InvalidIdentifierError",
    "LLMGenerationConfig",
    "LLMGenerationError",
    "LLMProvider",
    "HTTPProvider",
    "NoParentRowsError",
    "PromptContextError",
    "ProviderAttempt",
    "ProviderSpec",
    "ProvidersUnavailableError",
    "SemanticGenerator",
    "StructuralGenerator",
    "DerivationTypeError",
    "UnknownDerivationError",
    "UnknownProviderError",
    "UnsatisfiableConstraintError",
    "build_prompt",
    "derive_email",
    "missing_derivations",
    "register_derivation",
]
