"""data — Case data schema, sources, and database."""

from ai_courtroom.data.schema import CaseRecord, Outcome, Domain, DataSource, CurriculumStage
from ai_courtroom.data.case_db import CaseDatabase

__all__ = ["CaseRecord", "Outcome", "Domain", "DataSource", "CurriculumStage", "CaseDatabase"]
