"""Compressed sparse row storage for interaction matrices."""

from __future__ import annotations

import numpy as np


class CSRMatrix:
    """Store a two-dimensional sparse matrix in CSR format."""

    def __init__(
        self,
        data: np.ndarray,
        indices: np.ndarray,
        indptr: np.ndarray,
        shape: tuple[int, int],
    ) -> None:
        """Initialise a CSR matrix.

        Args:
            data: Non-zero values stored as ``float32``.
            indices: Column indices stored as ``int32``.
            indptr: Row offsets stored as ``int32``.
            shape: Matrix dimensions ``(number_of_rows, number_of_columns)``.
        """
        self.data = np.asarray(data, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.indptr = np.asarray(indptr, dtype=np.int32)
        self.shape = (int(shape[0]), int(shape[1]))

    @classmethod
    def from_coo(
        cls,
        rows: np.ndarray,
        cols: np.ndarray,
        values: np.ndarray,
        shape: tuple[int, int],
    ) -> "CSRMatrix":
        """Build a CSR matrix from coordinate (COO) entries.

        Entries are grouped by row in stable input order.

        Args:
            rows: Row indices for each value.
            cols: Column indices for each value.
            values: Values for each coordinate.
            shape: Matrix dimensions ``(number_of_rows, number_of_columns)``.

        Returns:
            A CSR matrix containing the supplied coordinates.

        Raises:
            ValueError: If input lengths or indices are invalid.
        """
        if len(shape) != 2:
            raise ValueError("shape must contain exactly two dimensions")

        row_array = np.asarray(rows).astype(np.int64, copy=False)
        col_array = np.asarray(cols).astype(np.int64, copy=False)
        value_array = np.asarray(values, dtype=np.float32)

        if row_array.ndim != 1 or col_array.ndim != 1:
            raise ValueError("rows and cols must be one-dimensional")
        if value_array.ndim != 1:
            raise ValueError("values must be one-dimensional")
        if not (row_array.size == col_array.size == value_array.size):
            raise ValueError("rows, cols, and values must have equal lengths")

        n_rows, n_cols = int(shape[0]), int(shape[1])
        if n_rows < 0 or n_cols < 0:
            raise ValueError("shape dimensions must be non-negative")
        if row_array.size and (
            np.any(row_array < 0)
            or np.any(row_array >= n_rows)
            or np.any(col_array < 0)
            or np.any(col_array >= n_cols)
        ):
            raise ValueError("coordinate index is outside matrix shape")

        order = np.argsort(row_array, kind="stable")
        sorted_rows = row_array[order]
        sorted_cols = col_array[order]
        sorted_values = value_array[order]

        indptr = np.zeros(n_rows + 1, dtype=np.int32)
        counts = np.ones(sorted_rows.size, dtype=np.int32)
        np.add.at(indptr, sorted_rows + 1, counts)
        indptr = np.cumsum(indptr, dtype=np.int32)

        return cls(
            data=sorted_values,
            indices=sorted_cols.astype(np.int32),
            indptr=indptr,
            shape=(n_rows, n_cols),
        )

    def row(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Return column indices and values for one row.

        Args:
            i: Zero-based row index.

        Returns:
            A tuple ``(indices, data)`` that is a view into CSR storage.

        Raises:
            IndexError: If ``i`` is outside the matrix.
        """
        row_index = int(i)
        if row_index < 0 or row_index >= self.shape[0]:
            raise IndexError("row index is outside matrix shape")

        start = int(self.indptr[row_index])
        end = int(self.indptr[row_index + 1])
        return self.indices[start:end], self.data[start:end]

    def nnz(self) -> int:
        """Return the number of stored non-zero entries."""
        return int(self.data.size)

    def to_dense(self) -> np.ndarray:
        """Convert the matrix to a dense ``float32`` array.

        This method is primarily intended for tests and small matrices.
        """
        dense = np.zeros(self.shape, dtype=np.float32)
        for row_index in range(self.shape[0]):
            indices, data = self.row(row_index)
            dense[row_index, indices] = data
        return dense