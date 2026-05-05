import os
import sys
import pytest
import asyncio
import pandas as pd
from unittest import mock

# Import the module under test
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
import FastLoadSDMCP as mcp_mod

@pytest.mark.asyncio
async def test_synthesize_single_table_tstr_file_not_found():
    result = await mcp_mod.synthesize_single_table_tstr("nonexistent.csv", "target")
    assert "error" in result
    assert "File not found" in result["error"]

@pytest.mark.asyncio
async def test_synthesize_single_table_tstr_target_missing(tmp_path):
    # Create a dummy CSV
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"A": [1, 2], "B": [3, 4]}).to_csv(csv_path, index=False)
    result = await mcp_mod.synthesize_single_table_tstr(str(csv_path), "target")
    assert "error" in result
    assert "Target column" in result["error"]

@pytest.mark.asyncio
async def test_synthesize_relational_data_no_dir():
    result = await mcp_mod.synthesize_relational_data("nonexistent_dir", "meta.json")
    assert "error" in result
    assert "Directory not found" in result["error"]

@pytest.mark.asyncio
async def test_evaluate_saved_model_tstr_model_not_found():
    result = await mcp_mod.evaluate_saved_model_tstr("no_model.pkl", "data.csv", "target")
    assert "error" in result
    assert "Model file not found" in result["error"]

@pytest.mark.asyncio
async def test_generate_from_saved_model_model_not_found():
    result = await mcp_mod.generate_from_saved_model("no_model.pkl")
    assert "error" in result
    assert "Model file not found" in result["error"]

@pytest.mark.asyncio
async def test_trigger_async_model_training_script_not_found(tmp_path):
    # Create dummy data dir and metadata file
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    meta_path = tmp_path / "meta.json"
    meta_path.write_text("{}")
    # Patch script path to a non-existent file
    with mock.patch.object(mcp_mod, "__file__", str(tmp_path / "FastLoadSDMCP.py")):
        result = await mcp_mod.trigger_async_model_training(str(data_dir), str(meta_path))
    assert "error" in result
    assert "Could not find" in result["error"]

@pytest.mark.asyncio
async def test_clean_csv_data_input_dir_not_found():
    result = await mcp_mod.clean_csv_data("nonexistent_dir")
    assert "error" in result
    assert "Input directory not found" in result["error"]

@pytest.mark.asyncio
async def test_create_sdv_metadata_dir_not_found():
    result = await mcp_mod.create_sdv_metadata("nonexistent_dir")
    assert "error" in result
    assert "Directory not found" in result["error"]

def test_normalize_foreign_keys_no_relationships():
    # Should return data unchanged if no relationships
    class DummyMeta:
        relationships = []
    data = {"A": pd.DataFrame({"Id": [1, 2]})}
    out = mcp_mod._normalize_foreign_keys(DummyMeta(), data)
    assert out == data

def test_get_synthesizer_gaussian():
    class DummyMeta: pass
    synth = mcp_mod._get_synthesizer(DummyMeta(), "gaussian", 10, mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock())
    assert synth is not None

def test_exit_gracefully(monkeypatch):
    with pytest.raises(SystemExit):
        mcp_mod.exit_gracefully(None, None)
