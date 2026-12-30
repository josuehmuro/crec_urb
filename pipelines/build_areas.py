"""Group every locality with 100,000 or more inhabitants into study areas and write config/areas.yaml."""
import yaml

from crec_urb import areas, census
from crec_urb.download import fetch_with_retries, jobs_for
from crec_urb.paths import CONFIG

HEADER = "# Written by pipelines/build_areas.py. Keys: INEGI localities whose 5 km margins overlap.\n"


class Dumper(yaml.SafeDumper):
    pass


# Keys such as 09 must stay text in any YAML reader
Dumper.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, '"' if s.isdigit() else None))


def main():
    needed = ("iter_2020", "mg_2020_nacional")
    for job in jobs_for({"states": [], "glc_tiles": {}, "national_limits": True}):
        if job["source"] in needed:
            print(fetch_with_retries(job), flush=True)
    found, _ = areas.build(census.localities(2020))
    text = yaml.dump(found, Dumper=Dumper, sort_keys=False, default_flow_style=None, width=110)
    (CONFIG / "areas.yaml").write_text(HEADER + text, encoding="utf-8", newline="\n")
    print(f"{len(found)} areas, {sum(len(a['localities']) for a in found.values())} localities")


if __name__ == "__main__":
    main()
