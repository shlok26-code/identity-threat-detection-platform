"""Population distributions without inferring benign activity from missing labels."""
import pandas as pd


def describe_population(events: pd.DataFrame, top_n: int):
    data = {
        'sample_events': len(events),
        'distinct_source_users': int(events['source_user'].nunique()),
        'distinct_source_computers': int(events['source_computer'].nunique()),
        'distinct_destination_computers': int(events['destination_computer'].nunique()),
        'source_to_destination_edges': len(set(zip(events['source_computer'], events['destination_computer']))),
        'elapsed_time_min_seconds': int(events['time_seconds'].min()),
        'elapsed_time_max_seconds': int(events['time_seconds'].max()),
        'duration_of_observed_sample_seconds': int(events['time_seconds'].max() - events['time_seconds'].min()),
        'missing_field_counts': {c: int((events[c] == '?').sum()) for c in
                                 ('destination_user','authentication_type','logon_type','authentication_orientation')},
        'outcomes': events['outcome'].value_counts().to_dict(),
        'authentication_types': events['authentication_type'].value_counts().head(top_n).to_dict(),
        'logon_types': events['logon_type'].value_counts().head(top_n).to_dict(),
        'authentication_orientation': events['authentication_orientation'].value_counts().to_dict(),
        'top_source_user_event_counts': events['source_user'].value_counts().head(top_n).to_dict(),
    }
    day_counts = (events.assign(relative_day=events['time_seconds'].floordiv(86400))
                       .groupby('relative_day').size().rename('sample_events').reset_index())
    return data, day_counts
