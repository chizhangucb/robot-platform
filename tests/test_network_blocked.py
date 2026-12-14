import socket

import pytest
from pytest_socket import SocketBlockedError


def test_tcp_socket_is_blocked():
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("127.0.0.1", 9))


def test_unix_socket_is_allowed():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.close()
