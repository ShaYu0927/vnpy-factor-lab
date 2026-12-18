"""Readable expression trees for diagnostic logs."""

from .expression_node import Node, OperatorNode


def format_tree(tree: Node) -> str:
    """
    @brief 将表达式树格式化为便于阅读的多行文本。

    @param tree (Node)
    """
    lines: list[str] = []

    def visit(node: Node, prefix: str, branch: str) -> None:
        """
        @brief 按当前深度写入节点并递归遍历子节点。

        @param node (Node)
        @param prefix (str)
        @param branch (str)
        """
        label = node.name if isinstance(node, OperatorNode) else node.to_formula()
        lines.append(prefix + branch + label)
        child_prefix = prefix + ("    " if branch == "└── " else "│   " if branch else "")
        for index, child in enumerate(node.children):
            visit(child, child_prefix, "└── " if index == len(node.children) - 1 else "├── ")

    visit(tree, "", "")
    return "\n".join(lines)


def describe_changes(parent: Node, child: Node) -> list[str]:
    """
    @brief Compare the child with its first parent, without guessing the genetic operation.

    @param parent (Node)
    @param child (Node)
    """
    changes: list[str] = []

    def compare(before: Node, after: Node, path: str) -> None:
        """
        @brief 对比同一位置上的表达式节点及其后代。

        @param before (Node)
        @param after (Node)
        @param path (str)
        """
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
