BASE_PATH_DISCOVERY_CYPHER = """
WITH
  p,
  source,
  destination,
  [node IN nodes(p) | labels(node)[0]] AS nodeTypesOnly,
  [node IN nodes(p) | COALESCE(node.label, labels(node)[0])] AS nodeLabels,
  [rel IN relationships(p) | type(rel)] AS relTypes
WITH
  source,
  destination,
  length(p) as path_length,
  reduce(
    path = nodeLabels[0],
    i IN range(0, size(relTypes) - 1) |
      path + ' --[' + relTypes[i] + ']--> ' + nodeLabels[i + 1]
  ) AS path_without_ids
RETURN DISTINCT
  path_without_ids,
  source,
  destination AS destination_entity,
  path_length
ORDER BY path_length ASC"""

PATH_DISCOVERY_CYPHER = (
    """MATCH p = (source:Admissions{hadm_id: $hadm_id})-[:!NEXT]->+(destination) WHERE destination <> source \n"""
    + BASE_PATH_DISCOVERY_CYPHER
)

PATIENT_HISTORY_CYPHER = {
    "discharge_notes": "MATCH p=(a:Admissions{hadm_id:$hadm_id})-[]-(source:Patients)-[:!NEXT]-+(destination) "
    + BASE_PATH_DISCOVERY_CYPHER,
    "raw": """MATCH p=(source:Admissions{hadm_id:$hadm_id})-[:STAY_DIAGNOSIS]-(diagnosis:Diagnoses)
MATCH (admission)-[:ADMITTED]-(patient:Patients)
MATCH (patient)-[:ADMITTED]-(otherAdmission:Admissions)-[:STAY_DIAGNOSIS]-(otherDiagnosis:Diagnoses)
WHERE otherAdmission.hadm_id <> admission.hadm_id
  AND otherAdmission.admittime < admission.admittime
  AND otherDiagnosis.icd_code = diagnosis.icd_code
AND otherDiagnosis.hadm_id <> admission.hadm_id
RETURN 
  otherDiagnosis.icd_code AS icd_code,
  otherDiagnosis.long_title AS diagnosis_name,
  count(DISTINCT otherDiagnosis.icd_code) as number_of_visits
ORDER BY number_of_visits DESC
""",
}
