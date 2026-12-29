"""Structured exception carrying originating traceback frame and cause chaining."""

from __future__ import annotations

import sys
from typing import Optional


class CustomException(Exception):
    def __init__(self, message: str, error_detail: Optional[BaseException] = None) -> None:
        self.raw_message = message
        self.error_detail = error_detail
        self.error_message = self.get_detailed_error_message(message, error_detail)
        super().__init__(self.error_message)
        if error_detail is not None:
            self.__cause__ = error_detail

    @staticmethod
    def get_detailed_error_message(message: str, error_detail: Optional[BaseException]) -> str:
        _, _, exc_tb = sys.exc_info()
        if exc_tb is not None:
            tb = exc_tb
            while tb.tb_next is not None:
                tb = tb.tb_next
            file_name = tb.tb_frame.f_code.co_filename
            line_number = tb.tb_lineno
        else:
            file_name = "Unknown File"
            line_number = 0
        detail = f"{type(error_detail).__name__}: {error_detail}" if error_detail else "None"
        return f"{message} | Error: {detail} | File: {file_name} | Line: {line_number}"

    def __str__(self) -> str:
        return self.error_message
