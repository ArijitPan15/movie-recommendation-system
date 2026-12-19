import unittest
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from fastapi import HTTPException

import main


class RecommendationTests(unittest.TestCase):
    def test_dense_and_sparse_matrix_recommendations_agree(self):
        data = pd.DataFrame({"title": ["A", "B", "C"]})
        vectors = np.array([[1., 0.], [0.8, 0.6], [0., 1.]])
        with patch.multiple(main, df=data, TITLE_TO_IDX={"a": 0}):
            for matrix in (vectors, csr_matrix(vectors)):
                with self.subTest(matrix=type(matrix).__name__), patch.object(main, "tfidf_matrix", matrix):
                    self.assertEqual(main.tfidf_recommend_titles(" A ", 1), [("B", 0.8)])

    def test_top_n_zero(self):
        with patch.multiple(main, df=pd.DataFrame({"title": ["A"]}), tfidf_matrix=np.ones((1, 1)), TITLE_TO_IDX={"a": 0}):
            self.assertEqual(main.tfidf_recommend_titles("A", 0), [])

    def test_invalid_local_index(self):
        with patch.multiple(main, df=pd.DataFrame({"title": ["A"]}), tfidf_matrix=np.ones((1, 1)), TITLE_TO_IDX={"a": -1}):
            with self.assertRaises(HTTPException) as raised:
                main.tfidf_recommend_titles("A")
            self.assertEqual(raised.exception.status_code, 500)


class TMDBTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_key_is_reported_without_import_failure(self):
        with patch.object(main, "TMDB_API_KEY", None):
            with self.assertRaises(HTTPException) as raised:
                await main.tmdb_get("/movie/popular", {})
            self.assertEqual(raised.exception.status_code, 503)

    async def test_upstream_error_body_not_exposed(self):
        async def handler(request):
            return httpx.Response(401, text="sensitive upstream content")
        real_client = httpx.AsyncClient
        with patch.object(main, "TMDB_API_KEY", "test-key"), patch.object(main.httpx, "AsyncClient", side_effect=lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)):
            with self.assertRaises(HTTPException) as raised:
                await main.tmdb_get("/movie/popular", {})
            self.assertEqual(raised.exception.status_code, 502)
            self.assertNotIn("sensitive", raised.exception.detail)
            self.assertNotIn("test-key", raised.exception.detail)

    async def test_invalid_upstream_json(self):
        async def handler(request):
            return httpx.Response(200, text="not JSON")
        real_client = httpx.AsyncClient
        with patch.object(main, "TMDB_API_KEY", "test-key"), patch.object(main.httpx, "AsyncClient", side_effect=lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)):
            with self.assertRaises(HTTPException) as raised:
                await main.tmdb_get("/movie/popular", {})
            self.assertEqual(raised.exception.status_code, 502)

    async def test_blank_search(self):
        with self.assertRaises(HTTPException) as raised:
            await main.tmdb_search("   ", page=1)
        self.assertEqual(raised.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
