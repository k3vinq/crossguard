#!/bin/bash
# Script to activate CrossGuard virtual environment

echo "🔧 Activating CrossGuard virtual environment..."
source venv/bin/activate

echo "✅ Virtual environment activated!"
echo "📦 Python path: $(which python)"
echo "📦 Pip path: $(which pip)"
echo ""
echo "📋 Available packages:"
echo "  • PyTorch $(python -c 'import torch; print(torch.__version__)')"
echo "  • PyTorch Geometric $(python -c 'import torch_geometric; print(torch_geometric.__version__)')"
echo "  • Transformers $(python -c 'import transformers; print(transformers.__version__)')"
echo "  • Slither $(slither --version)"
echo ""
echo "💡 To deactivate: run 'deactivate'"
echo "💡 To run the main project: python main.py" 