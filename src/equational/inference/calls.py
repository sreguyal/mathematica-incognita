"""Execute one plain prompt using the shared transport policy."""
from .execution import ExecutionSettings, RequestJob, execute_request
from .records import BudgetUnit, ModelRequest, OutputBudget


def call_model(client, model, policy, max_attempts, root, session, stage, prompt, kind, question_index=None):
    request = ModelRequest(kind, prompt, OutputBudget(policy.max_tokens, BudgetUnit.TOKENS))
    return execute_request(RequestJob(session, model, stage, question_index, request), client,
                           policy.execution, ExecutionSettings(max_attempts=max_attempts), root)
