"""
@brief 提供因子表达式树的遍历、子树替换和行情字段检查。
"""

from __future__ import annotations
from collections.abc import Iterator
from vnpy.alpha.expression.expression_node import FieldNode, Node, OperatorNode


def _replace(node: Node, path: tuple[int, ...], replacement: Node) -> Node:
    """
    @brief 替换指定位置的子树，只重建发生变化的路径。

    @param node (Node) 当前表达式树的根节点。
    @param path (tuple[int, ...]) 从根开始的零基参数下标序列，空元组表示根节点。
    @param replacement (Node) 替换到目标位置的节点或子树。
    @return 替换后的根节点，目标子树与替换内容相等时返回原根节点。
    @throws ValueError 路径越过叶节点，或包含非法或越界的下标。
    """
    if not path:
        # 相同内容不必创建新树。
        return node if node == replacement else replacement

    if not isinstance(node, OperatorNode):
        raise ValueError("replacement path continues beyond a leaf node")

    index = path[0]

    # 排除负数、布尔值和其他非整数下标。
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"path index must be an integer: {index!r}")

    if not 0 <= index < len(node.args):
        raise ValueError(
            f"path index {index} is out of range "
            f"for operator {node.name!r} with {len(node.args)} arguments"
        )

    old_child = node.args[index]
    new_child = _replace(old_child, path[1:], replacement)

    # 子树没有变化时，保留当前节点及其祖先。
    if new_child is old_child:
        return node

    children = list(node.args)
    children[index] = new_child
    return OperatorNode(node.name, tuple(children))


def _nodes(
    node: Node,
    path: tuple[int, ...] = (),
) -> Iterator[tuple[tuple[int, ...], Node]]:
    """
    @brief 先访问当前节点，再按参数顺序递归遍历子节点。

    @param node (Node) 开始遍历的节点。
    @param path (tuple[int, ...]) 当前节点的路径前缀，默认空元组表示根节点。
    @return 逐项产出（节点路径，节点）的迭代器。
    """
    yield path, node

    if isinstance(node, OperatorNode):
        for index, child in enumerate(node.args):
            yield from _nodes(child, path + (index,))


def _field_dependent(node: Node) -> bool:
    """
    @brief 按节点类型检查表达式树是否包含行情字段。

    @param node (Node) 待检查的表达式树根节点。
    @return 存在 FieldNode 时返回 True，否则返回 False。
    """
    return any(isinstance(child, FieldNode) for child in node.walk())


