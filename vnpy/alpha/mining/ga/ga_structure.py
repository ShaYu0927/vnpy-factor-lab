"""Ordered tree templates and compatible point replacements for warm-start GP."""

from __future__ import annotations

from vnpy.alpha.expression.expression_node import ConstantNode, FieldNode, Node, OperatorNode, WindowNode
from vnpy.alpha.expression.expression_operator import ArgumentKind, OperatorSpec, create_default_registry
from vnpy.alpha.mining.mining_config import SearchSpace


_REGISTRY = create_default_registry()


def operator_contract(spec: OperatorSpec, arity: int) -> tuple:
    """
    @brief The current registry returns numeric values from every operator.

    Windows are separate leaf values, never numeric expression replacements.
    Argument roles include the field-dependency requirements of EXPRESSION.

    @param spec (OperatorSpec)
    @param arity (int)
    """
    spec.validate_arity(arity)
    kinds = spec.argument_kinds or (ArgumentKind.EXPRESSION,) * arity
    if len(kinds) != arity:
        raise ValueError(f"argument roles do not match arity for {spec.name}")
    return "numeric", tuple(kind.value for kind in kinds)


def structure_signature(tree: Node) -> tuple:
    """
    @brief Retain ordered connections, leaf roles and operator argument contracts.

    Field and constant leaves remain distinct; their names/values are ignored.
    This is deliberately stricter than matching only depth and node count.

    @param tree (Node)
    """
    if isinstance(tree, OperatorNode):
        spec = _REGISTRY.get(tree.name)
        return ("operator", operator_contract(spec, len(tree.args)),
                tuple(structure_signature(child) for child in tree.args))
    if isinstance(tree, FieldNode):
        return ("field",)
    if isinstance(tree, ConstantNode):
        return ("constant",)
    if isinstance(tree, WindowNode):
        return ("window",)
    raise TypeError(f"unsupported expression node: {type(tree).__name__}")


def point_replacements(node: Node, space: SearchSpace) -> tuple[Node, ...]:
    """
    @brief Enumerate changed values with the same node role and return contract.

    @param node (Node)
    @param space (SearchSpace)
    """
    if isinstance(node, FieldNode):
        return tuple(FieldNode(name) for name in space.fields if name != node.name)
    if isinstance(node, WindowNode):
        return tuple(WindowNode(value) for value in space.windows if value != node.value)
    if isinstance(node, ConstantNode):
        return tuple(ConstantNode(value) for value in space.constants if value != node.value)
    if isinstance(node, OperatorNode):
        registry = _REGISTRY
        contract = operator_contract(registry.get(node.name), len(node.args))
        choices = []
        for name in space.operators:
            spec = registry.get(name)
            if (name != node.name and spec.min_args <= len(node.args) <= spec.max_args
                    and operator_contract(spec, len(node.args)) == contract):
                choices.append(OperatorNode(name, node.args))
        return tuple(choices)
    raise TypeError(f"unsupported expression node: {type(node).__name__}")
