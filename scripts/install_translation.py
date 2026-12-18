"""Install Argos Translate English<->Hindi packages for offline translation."""
import argostranslate.package
import argostranslate.translate

argostranslate.package.update_package_index()
packages = argostranslate.package.get_available_packages()
for source, target in (("en", "hi"), ("hi", "en")):
    match = next((p for p in packages if p.from_code == source and p.to_code == target), None)
    if not match:
        print(f"No Argos package currently listed for {source}->{target}")
        continue
    path = match.download()
    argostranslate.package.install_from_path(path)
    print(f"Installed offline translation: {source}->{target}")
