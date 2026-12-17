"""
SOAPGraph: a multi-modal pipeline for generating SOAP notes from EHRs.

Package layout:
- soapgraph.data: MIMIC-IV acquisition and Neo4j ingestion — data.mimic
  (raw/tabular/notes acquisition, note-to-graph pipeline), data.interim
  (dataset sampling), data.neo4j (graph client + schema models).
  Note that the tabular data ingestion albeit done, is not used in the
  current version of the pipeline, which is focused on the notes dataset
  and will be part of future work.
- soapgraph.modeling: retrieval, generation, classification, and evaluation
  of SOAP notes, plus provider wrappers under modeling.wrappers.
- soapgraph.results: result generation and evaluation entry points.
- soapgraph.config: environment-driven configuration.
"""
