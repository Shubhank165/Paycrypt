#!/usr/bin/env python3
"""
PayCrypt Setup Validation Script
Checks if everything is properly configured
"""

import sys
import os
from pathlib import Path
import importlib.util

# Colors
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
BOLD = '\033[1m'
END = '\033[0m'


def print_header(text):
    print(f"\n{BOLD}{BLUE}{'='*70}{END}")
    print(f"{BOLD}{BLUE}{text.center(70)}{END}")
    print(f"{BOLD}{BLUE}{'='*70}{END}\n")


def check(condition, message):
    if condition:
        print(f"{GREEN}✓{END} {message}")
        return True
    else:
        print(f"{RED}✗{END} {message}")
        return False


def check_python():
    """Check Python version."""
    print_header("Python Environment")
    version = sys.version_info
    return check(
        version.major == 3 and version.minor >= 10,
        f"Python {version.major}.{version.minor}.{version.micro} (3.10+ required)"
    )


def check_venv():
    """Check virtual environment."""
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    return check(in_venv, f"Virtual environment: {sys.prefix if in_venv else 'Not activated'}")


def check_packages():
    """Check required packages."""
    print_header("Required Packages")
    
    packages = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'fastapi': 'FastAPI',
        'flwr': 'Flower',
        'networkx': 'NetworkX',
        'sklearn': 'Scikit-learn',
        'pydantic': 'Pydantic',
        'pydantic_settings': 'Pydantic Settings',
        'prometheus_client': 'Prometheus Client',
    }
    
    results = []
    for package, name in packages.items():
        spec = importlib.util.find_spec(package)
        results.append(check(spec is not None, f"{name}"))
    
    return all(results)


def check_env_file():
    """Check .env file."""
    print_header("Configuration")
    
    env_path = Path('.env')
    exists = env_path.exists()
    check(exists, ".env file exists")
    
    if not exists:
        print(f"{YELLOW}→{END} Copy .env.example to .env or it will be created")
        return False
    
    return True


def check_directories():
    """Check/create required directories."""
    print_header("Directory Structure")
    
    dirs = ['models/registry', 'logs', 'outputs', 'secrets', 'data/generated']
    
    for dir_path in dirs:
        path = Path(dir_path)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            print(f"{YELLOW}→{END} Created: {dir_path}")
        else:
            print(f"{GREEN}✓{END} {dir_path}")
    
    return True


def check_project_structure():
    """Check project structure."""
    print_header("Project Structure")
    
    required_paths = [
        'src/core/types.py',
        'src/models/fraud_classifier.py',
        'src/federated/aggregation.py',
        'src/agents/base.py',
        'src/api/main.py',
        'tests/test_compliance.py',
    ]
    
    results = []
    for path in required_paths:
        exists = Path(path).exists()
        results.append(check(exists, f"{path}"))
    
    return all(results)


def run_validation():
    """Run all validation checks."""
    print_header("PayCrypt Setup Validation")
    print("Checking system configuration...\n")
    
    checks = [
        check_python(),
        check_venv(),
        check_packages(),
        check_env_file(),
        check_directories(),
        check_project_structure(),
    ]
    
    print_header("Summary")
    
    passed = sum(checks)
    total = len(checks)
    
    print(f"Checks passed: {passed}/{total}\n")
    
    if all(checks):
        print(f"{GREEN}{BOLD}✅ All checks passed! System is ready.{END}\n")
        print("Next steps:")
        print("  1. Run standalone demo: python scripts/standalone_demo.py")
        print("  2. Run tests: pytest tests/ -v")
        print("  3. Start API: uvicorn src.api.main:app --reload")
        print("")
        return 0
    else:
        print(f"{RED}{BOLD}❌ Some checks failed.{END}\n")
        print("Fix the issues above, then:")
        print("  - Install packages: pip install -r requirements.txt")
        print("  - Activate venv: source venv/bin/activate")
        print("")
        return 1


if __name__ == '__main__':
    sys.exit(run_validation())
