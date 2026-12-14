"""Write the named basic structural-law candidates."""

from equational.questions.question_objects import Candidate
from equational.questions.writing_utils.structural_library import deduplicate, op
from equational.theories.properties import binary_laws


def write_basic_candidates():
    candidates = [Candidate("basic", f"original:{name}", name, law)
                  for name, law in binary_laws(op).items()]
    return deduplicate(candidates)
