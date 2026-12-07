"""Shared utility functions."""

import ast


def compile_check(code: str) -> bool:
    """Check if Python code compiles (parses) without syntax errors.
    
    This is a free check (no LLM call needed) that can filter out
    obviously broken code before running expensive test execution.
    
    Args:
        code: Python code string to check
        
    Returns:
        True if code compiles, False otherwise
    """
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False
