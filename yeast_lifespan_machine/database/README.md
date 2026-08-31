# Yeast Lifespan Machine Database

The database schema and migrations are handled with [django](https://www.djangoproject.com/). This allowed me to i) create the schema is python syntax ii) create a python api iii) have an automatically generated web interface to the database (these have since been removed, but were useful at the time.)

[Database model definitions](ylm/models.py) can be found in database/ylm/models.py.


#### How to use the django models from a client computer:

```
## Add database folder to your python path and import modules
sys.path.append('/path/to/folder_containing_repo')
import yeast_lifespan_machine as ylm
ylm.db.connect() ## connects to the local MySQL database using the YLM_DB_* environment variables
```
#### Query Scope table
```
## If you know the name of the scope that you want
returned_scope_obj = ylm.db.models.Scope.objects.get(name='YLM1-Green')
## All scopes with this pixel size
several_scope_objs = ylm.db.models.Scope.object.filter(pixel_size=0.01625)
```
