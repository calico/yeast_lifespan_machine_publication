from setuptools import setup

def collect_requirements():
    with open('requirements/base.txt', 'r') as reqs:
        return [r.strip() for r in reqs.readlines()]

setup(
    name='yeast_lifespan_machine',
    version='0.1.0',
    description='Code related to Yeast Lifespan Machine project @ Calico',
    url='https://github.com/calico/yeast_lifespan_machine_publication',
    project_urls={
        'Bug Tracker': 'https://github.com/calico/yeast_lifespan_machine_publication/issues',
        'Source Code': 'https://github.com/calico/yeast_lifespan_machine_publication',
    },
    packages=['yeast_lifespan_machine'],
    include_package_data=True,
    python_requires='>=3.9',
    data_files=['config.json'],
    install_requires=collect_requirements(),
    author='Nate Thayer',
    author_email='nate@calicolabs.com',
    license='MIT',
    classifiers=[
        'License :: OSI Approved :: MIT License',
    ],
)
