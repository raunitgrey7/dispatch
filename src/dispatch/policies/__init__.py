"""Dispatch policies.

Every policy answers the same question at every order arrival: which vehicle
takes this order, and optionally how should the fleet's remaining routes look.
``registry.make_policy`` builds a policy by name so that the evaluation, the
benchmark and the API never special-case a policy.
"""

from dispatch.policies.base import Policy
from dispatch.policies.registry import POLICY_NAMES, available_policies, make_policy

__all__ = ["POLICY_NAMES", "Policy", "available_policies", "make_policy"]
