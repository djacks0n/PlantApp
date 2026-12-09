
create policy "app can delete observation images"
on storage.objects for delete
to anon
using (bucket_id = 'observation-images');
