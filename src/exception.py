import sys


def error_message_detail(error_message, error_detail):
    """
    Extract detailed information about the exception.
    """

    if error_detail is None:
        return error_message

    if hasattr(error_detail, "exc_info"):
        exc_type, exc_value, exc_tb = error_detail.exc_info()
    else:
        exc_type, exc_value, exc_tb = error_detail

    if exc_tb is None:
        return error_message

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno

    error_message = (
        f"Error occurred in python script: [{file_name}] "
        f"at line number [{line_number}] "
        f"error message: [{error_message}]"
    )

    return error_message


class CustomException(Exception):

    def __init__(self, error_message, error_detail=None):
        super().__init__(error_message)

        self.error_message = error_message_detail(
            error_message,
            error_detail
        )

    def __str__(self):
        return self.error_message
