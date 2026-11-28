import unittest
from unittest.mock import patch

import torch

from models.address_reader import AddressReader


class GraphAddressReaderTests(unittest.TestCase):
    def test_multibyte_neighbors_do_not_extend_an_ascii_graph_address(self):
        text = "查Q123在P45中"
        raw = text.encode()
        subject = raw.index(b"Q123")
        predicate = raw.index(b"P45")
        reader = AddressReader(address_kind="graph")
        roles = torch.zeros(1, len(raw), 3)
        roles[0, subject:subject + len(b"Q123") + 1, 1] = 10
        roles[0, predicate:predicate + len(b"P45") + 1, 2] = 10
        category = torch.tensor([[10., 0., 0.]])
        with patch.object(reader, "forward", return_value=(roles, category)):
            result, = reader.read([text])
        self.assertEqual(result.key, (123, 45, 0))

        category = torch.tensor([[0., 0., 10.]])
        with patch.object(reader, "forward", return_value=(roles, category)):
            self.assertEqual(reader.read([text]), [None])
