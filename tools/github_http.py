"""Keep authenticated GitHub evidence requests on their original endpoint."""

import http.client
import urllib.request
from typing import IO


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> None:
        # urllib reports the redirect as an HTTP error to the original caller.
        return None


OPENER = urllib.request.build_opener(_NoRedirects)
