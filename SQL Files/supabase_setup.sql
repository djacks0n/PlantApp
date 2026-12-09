
create table if not exists app_users (
  id uuid primary key default gen_random_uuid(),
  username text unique not null,
  password_hash text not null,
  salt text not null,
  created_at timestamptz default now()
);

create table if not exists observations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references app_users(id) on delete cascade,
  filename text,
  image_path text not null,
  image_url text not null,
  species text not null,
  common_name text,
  is_invasive boolean not null,
  confidence real,
  model_used text,
  latitude double precision,
  longitude double precision,
  location_source text,       -- 'photo', 'browser', or null
  observed_at timestamptz,
  created_at timestamptz default now()
);

--supabase storage

insert into storage.buckets (id, name, public)
values ('observation-images', 'observation-images', true)
on conflict (id) do nothing;

create policy "app can upload observation images"
on storage.objects for insert
to anon
with check (bucket_id = 'observation-images');

-- Lets the app delete photos when an observation is removed
create policy "app can delete observation images"
on storage.objects for delete
to anon
using (bucket_id = 'observation-images');
