"""
Basic System Test
Quick test to verify everything works
"""

print("🧪 BASIC SYSTEM TEST")
print("="*60)

# Test 1: Check imports
print("\n📦 Test 1: Checking imports...")
try:
    from config.settings import settings
    print("   ✅ Settings imported")
    
    from src.core.rag_engine import NepalLegalRAG
    print("   ✅ RAG engine imported")
    
    from src.processors.chunker import DocumentChunker
    print("   ✅ Chunker imported")
    
    print("   ✅ All imports successful!")
    
except Exception as e:
    print(f"   ❌ Import failed: {e}")
    exit(1)

# Test 2: Check API key
print("\n🔑 Test 2: Checking API key...")
if settings.openai_api_key and settings.openai_api_key.startswith('sk-'):
    print(f"   ✅ API key found: {settings.openai_api_key[:15]}...")
else:
    print("   ❌ API key not found or invalid")
    print("   Please set OPENAI_API_KEY in .env file")
    exit(1)

# Test 3: Initialize system
print("\n🚀 Test 3: Initializing RAG system...")
try:
    rag = NepalLegalRAG()
    print("   ✅ System initialized successfully!")
except Exception as e:
    print(f"   ❌ Initialization failed: {e}")
    exit(1)

# Test 4: Check database
print("\n💾 Test 4: Checking database...")
try:
    stats = rag.get_statistics()
    print(f"   ✅ Procurement chunks: {stats['procurement_chunks']}")
    print(f"   ✅ Constitution chunks: {stats['constitution_chunks']}")
    print(f"   ✅ Total chunks: {stats['total_chunks']}")
except Exception as e:
    print(f"   ❌ Database check failed: {e}")
    exit(1)

print("\n" + "="*60)
print("✅ BASIC TEST PASSED!")
print("="*60)
print("\nYour system is working! Ready for full test.\n")