import logging
import os
import sys
import structlog
from services.config import get_settings

_CONFIGURED = False


def configure_logging(level_name: str | None = None) -> None:
    '''Configure standard library and structlog structured logging once.'''
    # Avoid reconfiguring handlers after initial setup
    global _CONFIGURED
    if _CONFIGURED:
        return

    settings = get_settings()
    resolved_level_name = (
        level_name
        or settings.log_level
        or os.getenv('LOG_LEVEL')
        or 'INFO'
    ).strip().upper()
    log_level = getattr(logging, resolved_level_name, logging.INFO)

    # Route standard library logs through stdout so CLI and service logs stay unified
    logging.basicConfig(
        format='%(message)s',
        stream=sys.stdout,
        level=log_level,
        force=True,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt='iso', utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str = 'nimasa') -> structlog.stdlib.BoundLogger:
    '''Return a configured structlog logger bound to the given module or service name.'''
    configure_logging()
    return structlog.get_logger(name)


if __name__ == '__main__':
    configure_logging()
    log = get_logger('nimasa.logger_check')
    log.info('logger_ready', service='ai_sentinel_maritime')