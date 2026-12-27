from aas2rto.utils.process_pools import create_process_pool, get_process_pool_context


def double(x: int) -> int:
    return 2 * x


class Test__ProcessPools:
    def test__context_never_fork(self):
        # Act
        start_method = get_process_pool_context().get_start_method()

        # Assert
        assert start_method in ("forkserver", "spawn")

    def test__pool_runs_module_level_function(self):
        # Act
        with create_process_pool(2) as pool:
            result = pool.map(double, [1, 2, 3])

        # Assert
        assert sorted(result) == [2, 4, 6]
