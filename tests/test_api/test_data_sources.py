from api.routes import data_sources as data_sources_route

def test_get_data_sources(client):
    response = client.get("/data-sources/")
    print(response.json())
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data, list)

    for source in data:
        assert "id" in source
        assert "name" in source


def test_get_tables(client):

    source_id = "persona"

    response = client.get(f"/data-sources/{source_id}/tables")
    print(response.json())
    assert response.status_code == 200

    tables = response.json()
    assert isinstance(tables, list)

    for table in tables:
        assert "name" in table
        assert "row_count" in table
        assert isinstance(table["row_count"], int)


def test_get_table_schema(client):

    source_id = "persona"
    table_name = "personas"

    response = client.get(f"/data-sources/{source_id}/tables/{table_name}/schema")
    print(response.json())
    assert response.status_code == 200

    schema = response.json()

    assert schema["table"] == table_name
    assert isinstance(schema["columns"], list)

    for column in schema["columns"]:
        assert "name" in column
        assert "data_type" in column
        assert "cardinality" in column


def test_invalid_data_source(client):

    response = client.get("/data-sources/invalid-source/tables")
    print(response.json())
    assert response.status_code == 404


def test_invalid_table(client):
    response = client.get("/data-sources/personas/tables/invalid-table/schema")
    print(response.json())
    assert response.status_code == 404
