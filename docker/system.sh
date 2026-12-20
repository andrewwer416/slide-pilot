#!/bin/sh
# Package sources and credentials are only available in this build step.
set -eu

fail() {
    echo "Slide Pilot: $*" >&2
    exit 1
}

if [ "${REQUIRE_REDHAT_REPO:-0}" = 1 ] || [ -f /etc/redhat-release ]; then
    [ "${REQUIRE_REDHAT_REPO:-0}" = 1 ] || fail "RHEL builds require SLIDE_PILOT_REDHAT_REPO."
    [ -f /etc/redhat-release ] || fail "Select a RHEL 9 base with SLIDE_PILOT_BASE_IMAGE."
    repo=/etc/yum.repos.d/redhat.repo
    [ -s "$repo" ] && [ -r "$repo" ] || fail "Missing or empty redhat.repo build secret."
    if command -v dnf >/dev/null 2>&1; then
        manager=dnf
    elif command -v microdnf >/dev/null 2>&1; then
        manager=microdnf
    else
        fail "The RHEL base must include dnf or microdnf."
    fi

    # A fresh config and a single-file reposdir isolate the supplied repo from
    # base-image defaults. Disable plugins that regenerate redhat.repo.
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    mkdir "$work/repos"
    ln -s "$repo" "$work/repos/redhat.repo"
    printf '[main]\ngpgcheck=1\nlogdir=%s\n' "$work" > "$work/dnf.conf"
    echo "Slide Pilot: installing system packages from redhat.repo only ($manager)."
    if ! "$manager" --noplugins --config="$work/dnf.conf" \
        --setopt="reposdir=$work/repos" --setopt="cachedir=$work/cache" \
        --setopt=install_weak_deps=0 -y install \
        python3.11 python3.11-pip libreoffice-impress tesseract tesseract-langpack-eng \
        liberation-sans-fonts dejavu-sans-fonts libglvnd-glx libgomp glib2 >"$work/install.log" 2>&1; then
        # Repo URLs and tokens can appear in package-manager diagnostics.
        if grep -Eiq 'SSL certificate|certificate verify|Curl error \(60\)' "$work/install.log"; then
            fail "RPM TLS verification failed. Check the base image trust store and redhat.repo certificate paths."
        elif grep -Eiq 'no match|nothing provides|no package|unable to find a match' "$work/install.log"; then
            fail "Missing RPMs. Check BaseOS and AppStream coverage in redhat.repo for the package list in docker/system.sh."
        fi
        fail "RPM installation failed. Check enabled repositories, access, signing keys and network connectivity."
    fi
elif [ -f /etc/debian_version ]; then
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources
    apt-get update
    apt-get install -y --no-install-recommends libreoffice-impress tesseract-ocr \
        tesseract-ocr-eng libgl1 libglib2.0-0 libgomp1 fonts-liberation fonts-dejavu-core
    rm -rf /var/lib/apt/lists/*
else
    fail "Use the default Python image or a RHEL 9 base."
fi
