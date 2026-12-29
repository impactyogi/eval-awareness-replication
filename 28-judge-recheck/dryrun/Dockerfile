# A stand-in pod for run.sh: Linux, Python 3.12 and sshd, with shims for the GPU, the downloads and RunPod's stop command.
FROM python:3.12-slim-bookworm
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends openssh-server procps >/dev/null \
    && mkdir -p /run/sshd /workspace /root/.ssh && chmod 700 /root/.ssh
COPY requirements-tests.lock requirements-dryrun.txt /opt/
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install -q --no-cache-dir --require-hashes -r /opt/requirements-tests.lock \
    && /opt/venv/bin/pip install -q --no-cache-dir -r /opt/requirements-dryrun.txt
COPY bin/ /usr/local/bin/
COPY fake/ /opt/fake/
COPY rp_environment /etc/rp_environment
COPY authorized_keys /root/.ssh/authorized_keys
RUN chmod 755 /usr/local/bin/dry-* /usr/local/bin/runpodctl /usr/local/bin/nvidia-smi && chmod 600 /root/.ssh/authorized_keys
CMD ["/usr/sbin/sshd", "-D", "-e", "-o", "PasswordAuthentication=no"]
