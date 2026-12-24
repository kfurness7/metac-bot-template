# The locked box the bot's Python code runs in. The bot starts it with no internet, no
# keys, a read-only disk and tight limits. See bot/tools/python_box.py.
FROM python:3.12-slim
RUN pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore \
    "numpy>=2.1,<3" "scipy>=1.14,<2" "pandas>=2.2,<4"
COPY forecast.py runner.py /opt/bot/
# GPG_KEY is a harmless public value from the Python image. Blank, so any key stands out.
ENV GPG_KEY="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /tmp
USER 65534:65534
ENTRYPOINT ["python", "-I", "-u", "/opt/bot/runner.py"]
