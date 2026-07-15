import app

print("Routes registered:")
for rule in app.app.url_map.iter_rules():
    if 'model' in str(rule) or 'test' in str(rule):
        print(f"  {rule}")
