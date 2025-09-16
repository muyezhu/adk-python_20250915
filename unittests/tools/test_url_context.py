from google.adk.tools.url_context_tool import url_context
from google.adk.models.llm_request import LlmRequest
from google.genai import types
import pytest

# note we do not mock tool context for these tests as the URL Context tool does not use it for anything

@pytest.mark.asyncio
async def test_url_context():
  """Tests URL context with Gemini 2."""
  llm_request = LlmRequest(model="gemini-2.0-flash")
  await url_context.process_llm_request(tool_context=None, llm_request=llm_request)
  assert llm_request.config is not None
  assert llm_request.config.tools is not None
  assert llm_request.config.tools == [
      types.Tool(url_context=types.UrlContext())
  ]
  
@pytest.mark.asyncio
async def test_url_context_not_supported_in_gemini_1():
  """Tests URL context fails under Gemini 1"""
  llm_request = LlmRequest(model="gemini-1")
  with pytest.raises(ValueError) as e_info:
    await url_context.process_llm_request(tool_context=None, llm_request=llm_request)
  assert isinstance(e_info.value, ValueError)
  # check the error message mentions version 1 and gemini.
  assert "1.x" in e_info.exconly()
  assert "gemini" in e_info.exconly().lower()
  
@pytest.mark.asyncio
async def test_url_context_not_supported_in_other_models():
  """Tests URL context fails under all other models"""
  # fake model that will certainly never support search
  TEST_MODEL = "SEARCHLESS_MODEL_2000"
  llm_request = LlmRequest(model=TEST_MODEL)
  with pytest.raises(ValueError) as e_info:
    await url_context.process_llm_request(tool_context=None, llm_request=llm_request)
  assert isinstance(e_info.value, ValueError)
  # check the error message mentions the model passed to it
  assert TEST_MODEL in e_info.exconly()