# SyntheticDataMCPServer MCP Server

This project provides a high-performance MCP (Model Control Protocol) server for synthetic data generation, cleaning, and evaluation using the SDV (Synthetic Data Vault) library. It is designed for both single-table and multi-table (relational) data synthesis, with robust support for background training, metadata creation, and data cleaning.

## Features

- **Single-Table Synthesis & TSTR Evaluation**
  - Generate synthetic data using GaussianCopula, CTGAN, TVAE, or CopulaGAN.
  - Supports Train-on-Synthetic, Test-on-Real (TSTR) evaluation for regression and classification.
  - Handles feature engineering, log transforms, and high-cardinality filtering.

- **Multi-Table (Relational) Synthesis**
  - Preserves foreign key integrity and referential relationships.
  - Handles missing/extra tables, type mismatches, and orphaned records.
  - Supports downsampling for fast prototyping and scaling for production.

- **Model Training & Instant Generation**
  - Asynchronous background training for both single-table and multi-table models.
  - Instantly generate synthetic data from saved models (.pkl) for rapid prototyping.

- **Data Cleaning**
  - Cleans raw CSV exports for SDV compatibility.
  - Removes problematic columns, normalizes IDs, and handles Salesforce-specific quirks.

- **Metadata Creation**
  - Auto-detects table schemas and relationships from a directory of CSVs.
  - Generates SDV-compatible metadata JSON files.

## Usage

### Starting the Server

```bash
python src/FastLoadSDMCP.py
```

The server will start on `http://0.0.0.0:9001` by default.

### Starting the MCP Inspector

To inspect and interact with the MCP server, you can use the MCP Inspector tool:

```bash
npx @modelcontextprotocol/inspector MCP_TIMEOUT_MS=300000 MCP_REQUEST_TIMEOUT=300000 --transport sse --url http://localhost:9001/sse
```

This will launch the inspector with extended timeouts and connect to your local MCP server using SSE transport.

### Key Tools (APIs)

- **synthesize_single_table_tstr**: Generate and evaluate synthetic data for a single table.
- **synthesize_relational_data**: Generate synthetic data for multiple related tables.
- **evaluate_saved_model_tstr**: Evaluate a pre-trained single-table model on real data.
- **generate_from_saved_model**: Instantly generate multi-table synthetic data from a saved model.
- **trigger_async_model_training**: Start background training for multi-table models.
- **trigger_async_single_model_training**: Start background training for single-table models.
- **clean_csv_data**: Clean a directory of CSV files for SDV compatibility.
- **create_sdv_metadata**: Auto-generate SDV metadata from a directory of CSVs.

### Example Workflow

1. **Clean your raw CSVs:**
   - Use `clean_csv_data` to prepare your data.

2. **Create metadata:**
   - Use `create_sdv_metadata` to generate a metadata JSON file.

3. **Train a model:**
   - Use `trigger_async_model_training` (multi-table) or `trigger_async_single_model_training` (single-table).

4. **Generate synthetic data:**
   - Use `generate_from_saved_model` or `synthesize_relational_data`.

5. **Evaluate utility:**
   - Use `synthesize_single_table_tstr` or `evaluate_saved_model_tstr` for TSTR evaluation.

## Requirements

- Python 3.7+
- pandas, numpy, scikit-learn, SDV, fastmcp
- (Optional) Salesforce data exports for cleaning

## Notes

- All tools are designed to be robust to data quirks and provide detailed diagnostics.
- Background training jobs are fully detached; monitor progress via log files.
- The server uses lazy loading for SDV to minimize startup time and avoid version conflicts.

## License

MIT License
