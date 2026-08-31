#!/bin/bash

# Install script for the annotator.

PYTHON_VERSION='3.9'

INSTALL_ROOT="$HOME/Applications"
REPO_NAME='yeast_lifespan_machine_publication'
REPO_PATH="$INSTALL_ROOT/$REPO_NAME"
ANNOTATOR_PATH="$REPO_PATH/yeast_lifespan_machine/annotation_tools/napari_annotator"
ENV="ylm-napari-env"
VENV_PATH="$ANNOTATOR_PATH/$VENV"
REQUIREMENTS_PATH="$ANNOTATOR_PATH/requirements.txt"
GITHUB_PATH="https://github.com/calico/yeast_lifespan_machine_publication.git"
ANNOTATOR_CMD="python3 -m yeast_lifespan_machine.annotation_tools.napari_annotator.annotator"
PIP_SATISFIED="already satisfied"
BRANCH='master'

# Check processor
echo -n "Checking processor..."

if uname -p | grep -q 'arm'
then
    MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh"
    MTYPE=`sysctl -n machdep.cpu.brand_string`
    if [[ $MTYPE == *"M1"* ]]
    then
        PTYPE="m1"
    elif [[ $MTYPE == *"M2"* ]]
    then
        PTYPE="m2"
    else
        echo "Unknown processor type: $MTYPE"
        exit 1
    fi
else
    PTYPE="intel"
    MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh"
fi

echo "$PTYPE."

# Check for curl
echo -n "Checking curl installation..."
CURL=`command -v curl`
if [ -z $CURL ]
then
    echo 'cURL not found. Please install.'
else
    echo "ok."
fi

# Install xcode command line tools if necessary
echo -n "Checking xcode installation..."
GIT="$(git --version 2>&1)"
xcode-select -p > /dev/null
if [[ $? -eq 2 ]] || [[ $GIT =~ "missing xcrun" ]]
then
    echo "xcode-select not installed."
    echo -n "Installing xcode-select..."
    xcode-select --install
    echo "PLEASE INSTALL XCODE AND RUN INSTALLER AGAIN."
    echo "Exiting."
    exit 0
else
    echo "ok."
fi

# Install miniconda if necessary
echo -n "Checking miniconda installation..."
MINICONDA=`command -v conda list`
if [ -z $MINICONDA ]
then
    echo 'miniconda not found.'
    echo 'Installing miniconda...'
    curl $MINICONDA_URL -o ./miniconda.sh
    bash ./miniconda.sh -b -p $HOME/miniconda3
    rm ./miniconda.sh
    source $HOME/miniconda3/bin/activate
    conda init bash
    conda init zsh
    conda update -n base -c defaults conda -y
else
    echo "ok."
fi

# set conda install path
echo -n "conda path: "
MINICONDA_PATH=$(dirname $(dirname $(which conda)))
echo $MINICONDA_PATH
MINICONDA_SOURCE="$MINICONDA_PATH/etc/profile.d/conda.sh"

# Clone or update repository
if [ ! -d "$REPO_PATH" ]
then
    echo 'Cloning repository...'
    mkdir -p "$INSTALL_ROOT"
    cd "$INSTALL_ROOT"
    # If this is failing, make sure our fine-grained token has not expired...
    git clone $GITHUB_PATH
fi


cd "$REPO_PATH"
echo -n "Checking for updates..."
# If this is failing, make sure our fine-grained token has not expired...
git fetch

echo -n "Switching to $BRANCH branch..."
# If this is failing, make sure our fine-grained token has not expired...
git checkout $BRANCH

echo -n "Updating..."
# If this is failing, make sure our fine-grained token has not expired...
git pull

export PYTHONPATH=`pwd`;$PYTHONPATH
cd "$REPO_PATH"

{
    echo "Activating virtual environment '$ENV'..."
    source $MINICONDA_SOURCE
    conda activate $ENV
} || {
    {
        echo "No matching virtual environment found, creating a new one..."
        #conda update -n $ENV -c defaults conda
        conda create -y -n $ENV -c conda-forge python=3.9
        source $MINICONDA_SOURCE
    } || {
        echo "Creating virtual environment failed."
        echo ""
        echo "******************************************"
        echo "*     If you have anaconda installed,    *"
        echo "*        run 'conda update conda'        *"
        echo "*     until no new updates are found.    *"
        echo "*                                        *"
        echo "* YOU MAY HAVE TO DO THIS SEVERAL TIMES! *"
        echo "******************************************"
        echo ""
        echo -n "Otherwise, contact the project maintainers (open an issue on GitHub) "
        echo "and include *all* the output in the Terminal window."
        exit 1
    }
    {
        echo "Activating virtual environment..."
        conda activate $ENV
    } || {
        echo "Activating virtual environment failed."
        echo -n "Contact the project maintainers (open an issue on GitHub) "
        echo "and include *all* the output in the Terminal window."
        exit 1
    }
}

{
    # Now in environment
    echo "Checking pip installation..."
    pip install --upgrade pip setuptools wheel | \
        grep -v "$PIP_SATISFIED"
    if [[ ${PIPESTATUS[0]} -ne 0 ]]
    then
        echo "Checking installation failed, exiting."
        conda deactivate
        exit 1
    fi

    echo "Checking package requirements..."
    case $PTYPE in
        intel)
            echo "Installing napari with pip..."
            pip install napari==0.4.* pyside2 | \
                grep -v "$PIP_SATISFIED"
            ;;
        m1 | m2)
            echo "Installing napari with conda..."
            conda install -y -n $ENV -c conda-forge pyqt
            pip install napari==0.4.* | \
                grep -v "$PIP_SATISFIED"
            ;;
        *)
            echo "Don't recognize processor '$PTYPE'. Exiting."
            exit 1
            ;;
    esac

    echo "Installing everything else..."
    pip install --no-cache-dir -r "$REQUIREMENTS_PATH" | \
        grep -v "$PIP_SATISFIED"
    if [[ ${PIPESTATUS[0]} -ne 0 ]]
    then
        echo "Checking package requirements failed, exiting."
        conda deactivate
        exit 1
    fi

    echo "Starting annotator..."
    $ANNOTATOR_CMD

    echo "Annotator exited, deactivating virtual environment..."
     conda deactivate

} || {

    # If anything after the 'activate' command fails,
    # this will run
    echo "Something went wrong, deactivating virtual environment..."
    conda deactivate
}
