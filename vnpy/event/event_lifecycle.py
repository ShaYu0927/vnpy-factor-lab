from .event_registry import ModuleRegistry


class ModuleLifecycle:
    """
    模块生命周期管理器
    """

    def __init__(self, registry: ModuleRegistry):
        """
        @brief 保存用于启停模块节点的注册表。

        :param registry: 模块注册表

        @param registry (ModuleRegistry)
        """
        self._registry = registry

    def start_module(self, name: str) -> bool:
        """
        @brief 启动指定模块

        :param name: 模块名称
        :return: True 启动成功 False 启动失败

        @param name (str)
        """
        node = self._registry.get(name)

        if node is None:
            print(f"[ModuleLifecycle] start failed: module not found: {name}")
            return False

        return node.start()

    def stop_module(self, name: str) -> bool:
        """
        @brief 停止指定模块

        :param name: 模块名称
        :return: True 停止成功 False 停止失败

        @param name (str)
        """
        node = self._registry.get(name)

        if node is None:
            print(f"[ModuleLifecycle] stop failed: module not found: {name}")
            return False

        return node.stop()

    def start_all(self) -> None:
        """
        @brief 启动所有模块
        """

        def _start(node):
            """
            @brief 启动一个已注册模块节点。

            @param node (ModuleNode)
            """
            node.start()

        self._registry.for_each(_start)

    def stop_all(self) -> None:
        """
        @brief 停止所有模块
        """

        def _stop(node):
            """
            @brief 停止一个已注册模块节点。

            @param node (ModuleNode)
            """
            node.stop()

        self._registry.for_each(_stop)

    def is_module_started(self, name: str) -> bool:
        """
        @brief 判断指定模块是否已经启动

        @param name (str)
        """
        node = self._registry.get(name)

        if node is None:
            return False

        return node.is_started()
