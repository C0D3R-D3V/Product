"""
Abstract Base Pipeline Class
"""
from abc import ABC, abstractmethod
from typing import Any, List, Dict, Optional
from datetime import datetime

from src.core.logging_config import get_logger
from src.core.exceptions import PipelineError

logger = get_logger("base_pipeline")


class BasePipeline(ABC):
    """Abstract base class for all pipelines"""
    
    def __init__(self, name: str):
        self.name = name
        self.logger = get_logger(f"pipeline.{name}")
        self.history: List[Dict[str, Any]] = []
        self.logger.info(f"Pipeline '{name}' initialized")
    
    def log_operation(
        self,
        operation: str,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
        duration_ms: Optional[float] = None
    ):
        """Log operation to history"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "inputs": self._sanitize_for_log(inputs),
            "outputs": self._sanitize_for_log(outputs),
            "duration_ms": duration_ms
        }
        self.history.append(entry)
        self.logger.info(f"Operation logged: {operation}")
    
    def _sanitize_for_log(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Remove sensitive data from logs"""
        if not isinstance(data, dict):
            return data
        
        sanitized = {}
        for key, value in data.items():
            if any(sensitive in key.lower() for sensitive in ['key', 'token', 'secret', 'password']):
                sanitized[key] = "***REDACTED***"
            elif isinstance(value, dict):
                sanitized[key] = self._sanitize_for_log(value)
            else:
                sanitized[key] = value
        return sanitized
    
    def export_history(self, filepath: str):
        """Export operation history to JSON"""
        import json
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2)
            self.logger.info(f"History exported: {filepath}")
        except Exception as e:
            self.logger.error(f"History export failed: {e}")
            raise PipelineError(f"Export failed: {e}")
    
    @abstractmethod
    async def process(self, *args, **kwargs):
        """Main processing method - must be implemented by subclasses"""
        pass