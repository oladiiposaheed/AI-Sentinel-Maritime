#!/usr/bin/env python
'''Django's command-line utility for administrative tasks.'''
from pathlib import Path
import os
import sys


def main() -> None:
    '''Run administrative tasks.'''
    # Support manage.py placed at compliance_core/, backend/, or project root
    here = Path(__file__).resolve().parent
    project_root = here.parent if here.name in ('backend', 'compliance_core') else here
    backend_dir = project_root / 'backend'
    compliance_dir = project_root / 'compliance_core'

    for candidate in (str(project_root), str(backend_dir), str(compliance_dir)):
        if Path(candidate).exists() and candidate not in sys.path:
            sys.path.insert(0, candidate)

    settings_mod = (os.environ.get('DJANGO_SETTINGS_MODULE') or 'compliance_core.settings').strip()
    os.environ['DJANGO_SETTINGS_MODULE'] = settings_mod or 'compliance_core.settings'

    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            'Could not import Django. Ensure your virtual environment is activated '
            'and Django is installed.'
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()