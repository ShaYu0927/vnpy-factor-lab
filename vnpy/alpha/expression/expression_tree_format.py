"""Readable expression trees for diagnostic logs."""

from .expression_node import Node, OperatorNode


def format_tree(tree: Node) -> str:
    lines: list[str] = []

    def visit(node: Node, prefix: str, branch: str) -> None:
        label = node.name if isinstance(node, OperatorNode) else node.to_formula()
        lines.append(prefix + branch + label)
        child_prefix = prefix + ("    " if branch == "└── " else "│   " if branch else "")
        for index, child in enumerate(node.children):
            visit(child, child_prefix, "└── " if index == len(node.children) - 1 else "├── ")

    visit(tree, "", "")
    return "\n".join(lines)


def describe_changes(parent: Node, child: Node) -> list[str]:
    """Compare the child with its first parent, without guessing the genetic operation."""
    changes: list[str] = []

    def compare(before: Node, after: Node, path: str) -> None:
        if before == after:
            return
        if (isinstance(before, OperatorNode) and isinstance(after, OperatorNode)
                and before.name == after.name and len(before.children) == len(after.children)):
            for index, (left, right) in enumerate(zip(before.children, after.children), 1):
                compare(left, right, f"{path}.{index}")
        else:
            changes.append(f"{path}: {before.to_formula()} → {after.to_formula()}")

    compare(parent, child, "根")
    return changes
